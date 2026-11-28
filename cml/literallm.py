"""Literal LM: condition the byte fallback on the event stream.

The stream interleaves template events with literal byte runs.  The mixed
model sees template and fill ids before each run; the ablated control sees
one generic EVENT token in their place.  Both have the same sequence
length, parameters, data, and steps, so the difference on literal bytes is
the value of the event state.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import cml
import fillcopy
import templates

LIT = 0
EVENT = 1
UNK = 2


@dataclass(slots=True)
class Vocab:
    tids: dict[tuple[bytes, ...], int]
    fills: dict[bytes, int]
    size: int
    byte_offset: int


def build_vocab(
    train: bytes,
    min_fill: int = 16,
    min_count: int = 16,
    max_n: int = 10,
    max_holes: int = 2,
    min_fixed: int = 16,
    max_fills: int = 0,
) -> tuple[Vocab, dict[tuple[bytes, ...], int]]:
    lib = fillcopy.induce(train, min_fill, min_count, max_n, max_holes, min_fixed)
    tids = {key: i + 3 for i, key in enumerate(sorted(lib))}
    fills: Counter[bytes] = Counter()
    for event in fillcopy.parse(train, lib, min_fill, max_n):
        if isinstance(event, templates.Hit):
            fills.update(event.fills)
    limit = max_fills if max_fills > 0 else None
    order = [value for value, _ in fills.most_common(limit)]
    fids = {value: len(tids) + i for i, value in enumerate(order)}
    byte_offset = len(tids) + len(order) + 3
    return Vocab(tids, fids, byte_offset + 256, byte_offset), lib


def stream(
    data: bytes,
    vocab: Vocab,
    lib: dict[tuple[bytes, ...], int],
    ablate: bool,
    min_fill: int = 16,
    max_n: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixed ids plus a byte mask.  Ablation keeps the length, not the ids."""
    ids: list[int] = []
    is_byte: list[bool] = []
    pending: list[int] = []

    def flush() -> None:
        if not pending:
            return
        ids.append(LIT)
        is_byte.append(False)
        for value in pending:
            ids.append(vocab.byte_offset + value)
            is_byte.append(True)
        pending.clear()

    for event in fillcopy.parse(data, lib, min_fill, max_n):
        if isinstance(event, templates.Lit):
            pending.extend(event.value)
            continue
        flush()
        tid = vocab.tids[event.key]
        ids.append(EVENT if ablate else tid)
        is_byte.append(False)
        for value in event.fills:
            if not ablate and value in vocab.fills:
                ids.append(vocab.fills[value])
                is_byte.append(False)
                continue
            ids.append(LIT)
            is_byte.append(False)
            for byte in value:
                ids.append(vocab.byte_offset + byte)
                is_byte.append(True)
    flush()
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(is_byte, dtype=torch.bool),
    )


def literal_bits(
    model: cml.Trunk,
    ids: torch.Tensor,
    mask: torch.Tensor,
    seq: int,
    batch: int,
) -> tuple[float, int]:
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    mwins = mask.unfold(0, seq + 1, seq).contiguous()
    model.eval()
    bits = 0.0
    nbytes = 0
    with torch.no_grad():
        for x, m in zip(wins.split(batch), mwins.split(batch)):
            x = x.cuda()
            logits = model(x[:, :-1])
            target = x[:, 1:]
            keep = m[:, 1:].reshape(-1)
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
                reduction="none",
            )
            bits += float(ce[keep].double().sum()) / math.log(2)
            nbytes += int(keep.sum())
    return bits, nbytes


def total_bits(model: cml.Trunk, ids: torch.Tensor, seq: int, batch: int) -> float:
    """Bits for the whole stream: template ids, fill ids, and literal bytes."""
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    model.eval()
    bits = 0.0
    with torch.no_grad():
        for x in wins.split(batch):
            x = x.cuda()
            logits = model(x[:, :-1])
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
                reduction="none",
            )
            bits += float(ce.double().sum()) / math.log(2)
    return bits


class DualTrunk(cml.Trunk):
    """Event softmax on the structural vocab plus a 256-way byte head."""

    def __init__(
        self, vocab: int, d: int, layers: int, heads: int, seq: int, events: int
    ):
        super().__init__(vocab, d, layers, heads, seq)
        self.events = events
        self.byte_out = nn.Linear(d, 256, bias=False)

    def heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.hidden(x)
        return F.linear(h, self.tok.weight)[..., : self.events], self.byte_out(h)


def _dual_targets(target: torch.Tensor, byte_offset: int):
    is_byte = target >= byte_offset
    return (
        torch.where(is_byte, -100, target),
        torch.where(is_byte, target - byte_offset, -100),
    )


def dual_loss(model: DualTrunk, x: torch.Tensor, byte_offset: int) -> torch.Tensor:
    ev_logits, byte_logits = model.heads(x[:, :-1])
    ev_target, byte_target = _dual_targets(x[:, 1:], byte_offset)
    ev = F.cross_entropy(
        ev_logits.reshape(-1, byte_offset),
        ev_target.reshape(-1),
        ignore_index=-100,
    )
    by = F.cross_entropy(
        byte_logits.reshape(-1, 256),
        byte_target.reshape(-1),
        ignore_index=-100,
    )
    return ev + by


def train_dual(
    model: DualTrunk,
    wins: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
    byte_offset: int,
) -> float:
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    warmup = max(1, min(100, steps // 20))
    span = max(1, steps - warmup)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / span)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    model.train()
    started = time.time()
    for step in range(steps):
        idx = torch.randint(0, wins.size(0), (batch,))
        x = wins[idx].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = dual_loss(model, x, byte_offset)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    return time.time() - started


def dual_bits(
    model: DualTrunk, ids: torch.Tensor, seq: int, batch: int, byte_offset: int
) -> float:
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    model.eval()
    bits = 0.0
    with torch.no_grad():
        for x in wins.split(batch):
            x = x.cuda()
            ev_logits, byte_logits = model.heads(x[:, :-1])
            ev_target, byte_target = _dual_targets(x[:, 1:], byte_offset)
            ev = F.cross_entropy(
                ev_logits.reshape(-1, byte_offset),
                ev_target.reshape(-1),
                reduction="none",
                ignore_index=-100,
            )
            by = F.cross_entropy(
                byte_logits.reshape(-1, 256),
                byte_target.reshape(-1),
                reduction="none",
                ignore_index=-100,
            )
            bits += float((ev.double().sum() + by.double().sum())) / math.log(2)
    return bits


def run(
    train_bytes: int = 2_000_000,
    test_bytes: int = 100_000,
    steps: int = 2_000,
    batch: int = 32,
    seq: int = 256,
    d: int = 192,
    layers: int = 4,
    heads: int = 4,
    seed: int = 0,
    tag: str = "",
    max_fills: int = 0,
    no_byte: bool = False,
    dual: bool = False,
    no_ablated: bool = False,
    only_byte: bool = False,
) -> int:
    corpus = cml.code_scale_corpus(48_000_000)
    train = corpus.train[:train_bytes]
    test = corpus.test[:test_bytes]
    vocab, lib = build_vocab(train, max_fills=max_fills)
    tr_ids, tr_mask = stream(train, vocab, lib, False)
    te_ids, te_mask = stream(test, vocab, lib, False)
    ab_tr_ids, ab_tr_mask = stream(train, vocab, lib, True)
    ab_te_ids, ab_te_mask = stream(test, vocab, lib, True)
    print(
        f"library {len(lib):,} templates, {len(vocab.fills):,} fills; "
        f"mixed {len(tr_ids):,} tokens; test bytes {int(te_mask.sum()):,}",
        flush=True,
    )
    import bytecodec

    trunk_run = "codec-byte-model-code-756752-d448-l8-q2048"
    trunk = bytecodec.load_model(cml.RUNS / trunk_run / "model.pt")
    costs = bytecodec.literal_bits(bytecodec.FastByteCodec(trunk), test)
    trunk_bpb = float(costs.sum()) / max(len(test), 1)
    rows = []
    arms = [] if only_byte else [("mixed", tr_ids, tr_mask)]
    if not no_ablated and not only_byte:
        arms.append(("ablated", ab_tr_ids, ab_tr_mask))
    for name, ids, mask in arms:
        te = te_ids if name == "mixed" else ab_te_ids
        if dual:
            model = DualTrunk(
                vocab.size, d, layers, heads, seq, vocab.byte_offset
            ).cuda()
            wins = cml.windows(ids, seq)
            secs = train_dual(model, wins, steps, batch, 3e-4, vocab.byte_offset)
            total = dual_bits(model, te, seq, batch, vocab.byte_offset)
            bits, nbytes = total, len(test)
        else:
            model = cml.Trunk(vocab.size, d, layers, heads, seq).cuda()
            wins = cml.windows(ids, seq)
            secs = cml.train_loop(model, wins, steps, batch, 3e-4)
            tm = te_mask if name == "mixed" else ab_te_mask
            bits, nbytes = literal_bits(model, te, tm, seq, batch)
            total = total_bits(model, te, seq, batch)
        rows.append(
            {
                "arm": name,
                "literal_bpb": bits / max(nbytes, 1),
                "total_bpb": total / len(test),
                "params": sum(p.numel() for p in model.parameters()),
                "seconds": round(secs, 1),
            }
        )
        print(f"{name}: {rows[-1]}", flush=True)
    if not no_byte:
        byte_train = torch.tensor(list(train), dtype=torch.long)
        byte_test = torch.tensor(list(test), dtype=torch.long)
        byte_model = cml.Trunk(256, d, layers, heads, seq).cuda()
        byte_secs = cml.train_loop(
            byte_model, cml.windows(byte_train, seq), steps, batch, 3e-4
        )
        byte_total = total_bits(byte_model, byte_test, seq, batch)
        rows.append(
            {
                "arm": "byte",
                "literal_bpb": byte_total / len(test),
                "total_bpb": byte_total / len(test),
                "params": sum(p.numel() for p in byte_model.parameters()),
                "seconds": round(byte_secs, 1),
            }
        )
        print(f"byte: {rows[-1]}", flush=True)
    elif not rows:
        raise SystemExit("literal-lm: no arms to run")
    mixed = next((r for r in rows if r["arm"] == "mixed"), None)
    ablated = next((r for r in rows if r["arm"] == "ablated"), None)
    gain = (
        ablated["literal_bpb"] - mixed["literal_bpb"]
        if mixed is not None and ablated is not None
        else 0.0
    )
    total_gain = trunk_bpb - rows[0]["total_bpb"]
    text = "\n".join(
        [
            "# Literal LM: event-conditioned byte fallback",
            "",
            f"- code corpus `{corpus.sha[:12]}`, train {len(train):,} B, "
            f"held-out {len(test):,} B",
            f"- library {len(lib):,} templates; vocab {vocab.size:,}; "
            f"{int(te_mask.sum()):,} held-out literal bytes",
            f"- trunk d{d} x {layers} layers x {heads} heads, seq {seq}, "
            f"batch {batch}, {steps} steps",
            "- mixed: template and fill ids; ablated: one EVENT token and "
            "byte fallback for every fill",
            (
                "- head: dual (event softmax plus a 256-way byte head)"
                if dual
                else "- head: tied full-vocab softmax"
            ),
            f"- reference trunk `{trunk_run}`: {trunk_bpb:.4f} bpb",
            "",
            "| arm | literal bpb | total bpb | params | seconds |",
            "|---|---:|---:|---:|---:|",
            *[
                f"| {r['arm']} | {r['literal_bpb']:.4f} | "
                f"{r['total_bpb']:.4f} | {r['params']:,} | {r['seconds']} |"
                for r in rows
            ],
            "",
            "## Read",
            "",
            f"- {rows[0]['arm']} total bpb vs trunk: **{total_gain:+.4f}** "
            f"(gate +0.03 regression: {'PASS' if total_gain >= -0.03 else 'MISS'}).",
            (
                f"- event context changes literal bits by **{gain:+.4f} bpb**."
                if mixed is not None and ablated is not None
                else "- one-arm run; ablation not compared."
            ),
            "- this is a small control model, not the 30-60M T3a run; "
            "the ablation isolates structural memory at equal size and steps.",
            "",
            f"Took {sum(r['seconds'] for r in rows):.0f} s on one GPU.",
            "",
        ]
    )
    cml.write_text(cml.REPORTS / f"LITERAL-LM{tag}.md", text)
    cml.write_json(
        cml.REPORTS / f"literal-lm{tag}.json",
        {
            "rows": rows,
            "gain": gain,
            "trunk_bpb": trunk_bpb,
            "total_gain": total_gain,
            "git": cml.git_sha(),
        },
    )
    print(text)
    return 0
