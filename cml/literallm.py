"""Literal LM: condition the byte fallback on the event stream.

The stream interleaves template events with literal byte runs.  The mixed
model sees template and fill ids before each run; the ablated control sees
one generic EVENT token in their place.  Both have the same sequence
length, parameters, data, and steps, so the difference on literal bytes is
the value of the event state.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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
    max_templates: int = 0,
) -> tuple[Vocab, dict[tuple[bytes, ...], int]]:
    lib = fillcopy.induce(train, min_fill, min_count, max_n, max_holes, min_fixed)
    if max_templates > 0:
        keep = {
            key for key, _ in sorted(lib.items(), key=lambda kv: -kv[1])[:max_templates]
        }
        lib = {key: count for key, count in lib.items() if key in keep}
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


def stream_events(
    data: bytes,
    vocab: Vocab,
    lib: dict[tuple[bytes, ...], int],
    min_fill: int = 16,
    max_n: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Only event tokens; unknown fills are UNK and excluded from the loss."""
    ids: list[int] = []
    known: list[bool] = []
    literal = bytearray(len(data))
    pos = 0
    for event in fillcopy.parse(data, lib, min_fill, max_n):
        if isinstance(event, templates.Lit):
            literal[pos : pos + len(event.value)] = b"\x01" * len(event.value)
            pos += len(event.value)
            continue
        ids.append(vocab.tids[event.key])
        known.append(True)
        j = 0
        for element in event.key:
            if element.startswith(b"F"):
                pos += len(element) - 1
                continue
            value = event.fills[j]
            j += 1
            if value in vocab.fills:
                ids.append(vocab.fills[value])
                known.append(True)
            else:
                ids.append(UNK)
                known.append(False)
                literal[pos : pos + len(value)] = b"\x01" * len(value)
            pos += len(value)
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(known, dtype=torch.bool),
        torch.tensor(literal, dtype=torch.bool),
    )


def event_loss(model: cml.Trunk, x: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    logits = model(x[:, :-1])
    keep = known[:, 1:].reshape(-1)
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        x[:, 1:].reshape(-1),
        reduction="none",
    )
    return ce[keep].mean()


def train_events(
    model: cml.Trunk,
    wins: torch.Tensor,
    known: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
    on_step: Callable[[int], None] | None = None,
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
        k = known[idx].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = event_loss(model, x, k)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if on_step is not None and (step + 1) % max(1, steps // 5) == 0:
            on_step(step + 1)
    torch.cuda.synchronize()
    return time.time() - started


def event_bits(
    model: cml.Trunk,
    ids: torch.Tensor,
    known: torch.Tensor,
    seq: int,
    batch: int,
) -> float:
    seq = max(2, min(seq, ids.numel() - 1))
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    kwins = known.unfold(0, seq + 1, seq).contiguous()
    model.eval()
    bits = 0.0
    with torch.no_grad():
        for x, k in zip(wins.split(batch), kwins.split(batch)):
            x = x.cuda()
            logits = model(x[:, :-1])
            keep = k[:, 1:].reshape(-1)
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
                reduction="none",
            )
            bits += float(ce[keep].double().sum()) / math.log(2)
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


def run_pack_events(
    train: bytes,
    test: bytes,
    corpus: object,
    pack_path: Path,
    d: int,
    layers: int,
    heads: int,
    seq: int,
    steps: int,
    batch: int,
    tag: str,
    event_context: bool = False,
    curve: bool = False,
    seed: int = 0,
) -> int:
    """Shipped structural pack + trained event model + frozen byte trunk.

    With `event_context`, the event stream interleaves the literal bytes as
    context.  The frozen trunk codes those bytes, and they are decoded before
    the next event, so conditioning the event model on them is exact.
    """
    import bytecodec
    import codec as codec_mod

    entries = cml.read_pack(pack_path)
    units = tuple(e.data for e in entries)
    lex = codec_mod.Lexicon(units)

    def events(data: bytes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parse, _ = codec_mod.greedy_parse(data, lex, 16)
        ids: list[int] = []
        known: list[bool] = []
        literal = bytearray(len(data))
        pos = 0
        for sym in parse:
            if sym < 0:
                literal[pos] = 1
                if event_context:
                    ids.append(len(units) + data[pos])
                    known.append(False)
                pos += 1
                continue
            ids.append(sym)
            known.append(True)
            pos += len(units[sym])
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(known, dtype=torch.bool),
            torch.tensor(literal, dtype=torch.bool),
        )

    fit, val = train, b""
    if curve:
        cut = train.rfind(b"\n", 0, int(len(train) * 0.95)) + 1
        fit, val = train[:cut], train[cut:]
    tr_ids, tr_known, _ = events(fit)
    te_ids, te_known, te_lit = events(test)
    if tr_ids.numel() < 2 or te_ids.numel() < 2:
        raise SystemExit("literal-lm: pack has too few events on this split")
    seq = max(2, min(seq, tr_ids.numel() - 1, te_ids.numel() - 1))
    print(
        f"pack events {len(tr_ids):,} train / {len(te_ids):,} test; "
        f"{int(te_lit.sum()):,}/{len(test):,} literal bytes",
        flush=True,
    )
    model = cml.Trunk(
        len(units) + (256 if event_context else 0), d, layers, heads, seq
    ).cuda()
    wins = cml.windows(tr_ids, seq)
    known = tr_known.unfold(0, seq + 1, seq).contiguous()
    probe = None
    if val:
        va_ids, va_known, _ = events(val)
        val_bytes = max(len(val), 1)

        def probe(step: int) -> None:
            b = event_bits(model, va_ids, va_known, seq, batch)
            print(f"curve {step}: val event {b / val_bytes:.4f} bpb", flush=True)

    secs = train_events(model, wins, known, steps, batch, 3e-4, probe)
    ev = event_bits(model, te_ids, te_known, seq, batch)
    trunk = bytecodec.load_model(
        cml.RUNS / "codec-byte-model-code-756752-d448-l8-q2048" / "model.pt"
    )
    costs = bytecodec.literal_bits(bytecodec.FastByteCodec(trunk), test)
    lit = float(costs[te_lit.numpy()].sum())
    n = max(len(test), 1)
    event_bpb = ev / n
    literal_bpb = lit / n
    total_bpb = event_bpb + literal_bpb
    trunk_bpb = float(costs.sum()) / n
    coverage = 1 - int(te_lit.sum()) / n
    pack_bpb = 8 * len(lex.blob()) / n
    charged_bpb = total_bpb + pack_bpb
    gain = trunk_bpb - charged_bpb
    parse, _ = codec_mod.greedy_parse(test, lex, 16)
    rebuilt = bytearray()
    pos = 0
    for sym in parse:
        if sym < 0:
            rebuilt.append(test[pos])
            pos += 1
        else:
            rebuilt += units[sym]
            pos += len(units[sym])
    roundtrip = bytes(rebuilt) == test
    digest = hashlib.sha256(bytes(rebuilt)).hexdigest()
    pack_sha = hashlib.sha256(lex.blob()).hexdigest()
    exact = lines_total = off = 0
    for line in test.split(b"\n"):
        if not line:
            off += 1
            continue
        lines_total += 1
        exact += not bool(te_lit[off : off + len(line)].any())
        off += len(line) + 1
    exact_lines = exact / max(lines_total, 1)
    model_line = (
        f"- model `{cml.RUNS / f'struct-{tag}'}/model.pt`; config bound to the pack"
        if tag
        else None
    )
    lines = [
        "# Pack events: trained structure on a shipped pack",
        "",
        f"- pack `{pack_path}`: {len(units):,} units; code "
        f"`{corpus.sha[:12]}`, train {len(train):,} B, test {n:,} B",
        f"- event model d{d} x {layers} layers x {heads} heads, seq {seq}, "
        f"batch {batch}, {steps} steps, seed {seed}"
        + ("; literal bytes are context" if event_context else ""),
        "- bytes: frozen `-q2048` trunk; only pack event ids are trained",
        "",
        "| coverage | event bpb | literal bpb | total bpb | trunk bpb | "
        "params | seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {coverage:.3f} | {event_bpb:.4f} | {literal_bpb:.4f} | "
        f"{total_bpb:.4f} | {trunk_bpb:.4f} | "
        f"{sum(p.numel() for p in model.parameters()):,} | {secs:.0f} |",
        "",
        f"- payload {total_bpb:.4f} bpb (event + literal); pack table "
        f"`{len(lex.blob()):,}` B = {pack_bpb:.4f} bpb once",
        f"- exact lines {exact:,}/{lines_total:,} = {exact_lines:.3f}; "
        f"round-trip {'OK' if roundtrip else 'FAIL'}",
        f"- decode digest `{digest[:16]}`; pack sha `{pack_sha[:16]}`",
        *([model_line] if model_line else []),
        "",
        "## Read",
        "",
        f"- charged total {charged_bpb:.4f} bpb vs trunk {trunk_bpb:.4f}: "
        f"**{gain:+.4f}** (gate +0.03 regression: "
        f"{'PASS' if gain >= -0.03 else 'MISS'}).",
        f"- event ids cost {event_bpb:.4f} bpb; literals cost "
        f"{literal_bpb:.4f} at {int(te_lit.sum()):,}/{n:,} bytes; table "
        f"{pack_bpb:.4f} bpb.",
        "- **This total is a lower bound, not a codec.** It omits the parse",
        "  channel: a self-contained stream must also say where each span",
        "  starts, which costs 0.4355 bpb at 256 spans (`CMLZ.md`).",
        "- this trains only the event model; the frozen trunk supplies byte "
        "fallback and the pack supplies structure, so no 48 MB vocab build.",
        "",
        f"Took {secs:.0f} s on one GPU (plus frozen-trunk eval).",
        "",
    ]
    if tag:
        run_dir = cml.RUNS / f"struct-{tag}"
        cfg = {
            "d": d,
            "layers": layers,
            "heads": heads,
            "seq": seq,
            "vocab": model.tok.num_embeddings,
            "event_context": event_context,
            "pack": str(pack_path),
            "pack_sha": pack_sha,
            "digest": digest,
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": cfg, "state": model.state_dict()}, run_dir / "model.pt")
        cml.write_json(run_dir / "config.json", cfg)
    text = "\n".join(lines)
    cml.write_text(cml.REPORTS / f"LITERAL-LM{tag}.md", text)
    cml.write_json(
        cml.REPORTS / f"literal-lm{tag}.json",
        {
            "pack": str(pack_path),
            "units": len(units),
            "train_bytes": len(train),
            "test_bytes": n,
            "coverage": coverage,
            "event_bpb": event_bpb,
            "literal_bpb": literal_bpb,
            "total_bpb": total_bpb,
            "trunk_bpb": trunk_bpb,
            "gain": gain,
            "payload_bpb": total_bpb,
            "pack_bpb": pack_bpb,
            "charged_bpb": charged_bpb,
            "exact_lines": exact_lines,
            "roundtrip": roundtrip,
            "digest": digest,
            "pack_sha": pack_sha,
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": secs,
            "event_context": event_context,
            "seed": seed,
            "git": cml.git_sha(),
        },
    )
    print(text)
    return 0


def run_events(
    train: bytes,
    test: bytes,
    corpus: object,
    vocab: Vocab,
    lib: dict[tuple[bytes, ...], int],
    d: int,
    layers: int,
    heads: int,
    seq: int,
    steps: int,
    batch: int,
    tag: str,
) -> int:
    import bytecodec

    tr_ids, tr_known, _ = stream_events(train, vocab, lib)
    te_ids, te_known, te_lit = stream_events(test, vocab, lib)
    seq = max(2, min(seq, tr_ids.numel() - 1, te_ids.numel() - 1))
    print(
        f"events {len(tr_ids):,} train / {len(te_ids):,} test tokens; "
        f"{int(te_lit.sum()):,} literal bytes",
        flush=True,
    )
    model = cml.Trunk(vocab.byte_offset, d, layers, heads, seq).cuda()
    wins = cml.windows(tr_ids, seq)
    known = tr_known.unfold(0, seq + 1, seq).contiguous()
    secs = train_events(model, wins, known, steps, batch, 3e-4)
    ev = event_bits(model, te_ids, te_known, seq, batch)
    trunk = bytecodec.load_model(
        cml.RUNS / "codec-byte-model-code-756752-d448-l8-q2048" / "model.pt"
    )
    costs = bytecodec.literal_bits(bytecodec.FastByteCodec(trunk), test)
    lit = float(costs[te_lit.numpy()].sum())
    n = max(len(test), 1)
    event_bpb = ev / n
    literal_bpb = lit / n
    total_bpb = event_bpb + literal_bpb
    trunk_bpb = float(costs.sum()) / n
    gain = trunk_bpb - total_bpb
    lines = [
        "# Event-only structural LM",
        "",
        f"- code corpus `{corpus.sha[:12]}`, train {len(train):,} B, "
        f"held-out {len(test):,} B",
        f"- {len(lib):,} templates, {len(vocab.fills):,} fills in vocab; "
        f"{len(tr_ids):,} train / {len(te_ids):,} test event tokens",
        f"- event model d{d} x {layers} layers x {heads} heads, seq {seq}, "
        f"batch {batch}, {steps} steps",
        "- bytes: frozen `-q2048` trunk; only event tokens are trained",
        "",
        "| event bpb | literal bpb | total bpb | trunk bpb | params | seconds |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {event_bpb:.4f} | {literal_bpb:.4f} | {total_bpb:.4f} | "
        f"{trunk_bpb:.4f} | {sum(p.numel() for p in model.parameters()):,} | "
        f"{secs:.0f} |",
        "",
        "## Read",
        "",
        f"- total {total_bpb:.4f} bpb vs trunk {trunk_bpb:.4f}: "
        f"**{gain:+.4f}** (gate +0.03 regression: "
        f"{'PASS' if gain >= -0.03 else 'MISS'}).",
        f"- event bytes cost {event_bpb:.4f}; literals cost "
        f"{literal_bpb:.4f} at {int(te_lit.sum()):,}/{n:,} bytes.",
        "- this trains only the event model; the frozen trunk supplies byte "
        "fallback, so the 48 MB case is a training-data trade, not a GPU OOM.",
        "",
        f"Took {secs:.0f} s on one GPU (plus frozen-trunk eval).",
        "",
    ]
    text = "\n".join(lines)
    cml.write_text(cml.REPORTS / f"LITERAL-LM{tag}.md", text)
    cml.write_json(
        cml.REPORTS / f"literal-lm{tag}.json",
        {
            "train_bytes": len(train),
            "test_bytes": n,
            "templates": len(lib),
            "fills": len(vocab.fills),
            "event_bpb": event_bpb,
            "literal_bpb": literal_bpb,
            "total_bpb": total_bpb,
            "trunk_bpb": trunk_bpb,
            "gain": gain,
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": secs,
            "git": cml.git_sha(),
        },
    )
    print(text)
    return 0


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
    events_only: bool = False,
    max_templates: int = 0,
    pack_path: Path | None = None,
    event_context: bool = False,
    curve: bool = False,
) -> int:
    torch.manual_seed(seed)
    corpus = cml.code_scale_corpus(48_000_000)
    train = corpus.train[:train_bytes]
    test = corpus.test[:test_bytes]
    if events_only and pack_path is not None:
        return run_pack_events(
            train,
            test,
            corpus,
            pack_path,
            d,
            layers,
            heads,
            seq,
            steps,
            batch,
            tag,
            event_context,
            curve,
            seed,
        )
    vocab, lib = build_vocab(train, max_fills=max_fills, max_templates=max_templates)
    if events_only:
        return run_events(
            train, test, corpus, vocab, lib, d, layers, heads, seq, steps, batch, tag
        )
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
