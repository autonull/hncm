"""Structural LM: a generative LM over a shipped pack vocabulary.

The stream is a greedy longest-match parse of bytes.  Each pack span is one
token; each unmatched byte is one byte token.  The model predicts every next
token (spans and bytes), so it trains and generates end-to-end.  A span token
expands deterministically to its bytes, so generated streams decode to text.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import cml
import codec


def encode(data: bytes, units: tuple[bytes, ...]) -> torch.Tensor:
    lex = codec.Lexicon(units)
    parse, _ = codec.greedy_parse(data, lex, 16)
    ids = torch.tensor(parse, dtype=torch.long)
    neg = ids < 0
    ids[neg] = len(units) - 1 - ids[neg]
    return ids


def decode(ids: list[int] | torch.Tensor, units: tuple[bytes, ...]) -> bytes:
    nspans = len(units)
    out = bytearray()
    for idx in ids.tolist() if isinstance(ids, torch.Tensor) else ids:
        if idx < nspans:
            out += units[idx]
        else:
            out.append(idx - nspans)
    return bytes(out)


def byte_stream(data: bytes) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).astype(np.int64))


def train(
    model: cml.Trunk,
    wins: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
) -> float:
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    warmup = max(1, min(200, steps // 20))
    span = max(1, steps - warmup)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / span)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    model.train()
    started = time.time()
    for step in range(steps):
        idx = torch.randint(0, wins.size(0), (batch,))
        x = wins[idx].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    return time.time() - started


def bits(model: cml.Trunk, ids: torch.Tensor, seq: int, batch: int) -> float:
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x in wins.split(batch):
            x = x.cuda()
            logits = model(x[:, :-1])
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
                reduction="none",
            )
            total += float(ce.double().sum()) / math.log(2)
    return total


@torch.no_grad()
def generate(
    model: cml.Trunk,
    prompt: bytes,
    units: tuple[bytes, ...],
    nspans: int,
    seq: int,
    max_new: int,
    temperature: float,
    top_k: int,
    byte_only: bool,
) -> bytes:
    model.eval()
    ids = byte_stream(prompt) if byte_only else encode(prompt, units)
    out = ids.tolist()
    for _ in range(max_new):
        ctx = torch.tensor(out[-seq:], dtype=torch.long).cuda()[None]
        logits = model(ctx)[0, -1].float() / max(temperature, 1e-6)
        if top_k > 0:
            cut = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits[logits < cut] = float("-inf")
        nxt = int(torch.multinomial(torch.softmax(logits, -1), 1))
        out.append(nxt)
    return bytes(out) if byte_only else decode(out, units)


def run(
    pack_path: Path,
    train_bytes: int = 32_000_000,
    test_bytes: int = 756_752,
    d: int = 256,
    layers: int = 6,
    heads: int = 8,
    steps: int = 10_000,
    batch: int = 32,
    seq: int = 256,
    lr: float = 3e-4,
    seed: int = 0,
    tag: str = "",
    prompt: bytes = b"def ",
    max_new: int = 240,
    temperature: float = 0.8,
    top_k: int = 40,
    byte_only: bool = False,
) -> int:
    torch.manual_seed(seed)
    units = tuple(e.data for e in cml.read_pack(pack_path))
    corpus = cml.code_scale_corpus(48_000_000)
    train_data = corpus.train[:train_bytes]
    test_data = corpus.test[:test_bytes]
    tr_ids = byte_stream(train_data) if byte_only else encode(train_data, units)
    te_ids = byte_stream(test_data) if byte_only else encode(test_data, units)
    seq = max(2, min(seq, tr_ids.numel() - 1))
    vocab = 256 if byte_only else len(units) + 256
    wins = cml.windows(tr_ids, seq)
    model = cml.Trunk(vocab, d, layers, heads, seq).cuda()
    print(
        f"struct-lm: {'bytes' if byte_only else f'{len(units)} spans + bytes'}, "
        f"{len(tr_ids):,} train / {len(te_ids):,} test tokens, "
        f"vocab {vocab}",
        flush=True,
    )
    secs = train(model, wins, steps, batch, lr)
    total_bits = bits(model, te_ids, seq, batch)
    n = max(len(test_data), 1)
    roundtrip = decode(te_ids, units) == test_data if not byte_only else True
    digest = __import__("hashlib").sha256(test_data).hexdigest()
    sample = generate(
        model, prompt, units, len(units), seq, max_new, temperature, top_k, byte_only
    )
    if tag:
        run_dir = cml.RUNS / f"struct-lm-{tag}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "pack": str(pack_path),
            "units": None if byte_only else len(units),
            "d": d,
            "layers": layers,
            "heads": heads,
            "seq": seq,
            "byte_only": byte_only,
            "prompt": prompt.decode("utf-8", "replace"),
            "seed": seed,
        }
        torch.save({"cfg": cfg, "state": model.state_dict()}, run_dir / "model.pt")
        cml.write_json(run_dir / "config.json", cfg)
        (run_dir / "sample.txt").write_bytes(sample)
    lines = [
        "# Structural LM: pack-token generation",
        "",
        f"- pack `{pack_path}`: {len(units):,} spans; vocab {vocab}",
        f"- {'byte-only control' if byte_only else 'span + byte tokens'}, "
        f"d{d} x {layers} x {heads}, seq {seq}, batch {batch}, "
        f"{steps} steps, seed {seed}",
        f"- train {len(train_data):,} B / {len(tr_ids):,} tokens; "
        f"test {n:,} B / {len(te_ids):,} tokens",
        "",
        "| variant | params | val bits/token | val bits/byte | seconds |",
        "|---|---:|---:|---:|---:|",
        f"| {'bytes' if byte_only else f'pack-{len(units)}+bytes'} | "
        f"{sum(p.numel() for p in model.parameters()):,} | "
        f"{total_bits / max(len(te_ids), 1):.4f} | {total_bits / n:.4f} | "
        f"{secs:.0f} |",
        "",
        f"- test digest `{digest[:16]}`; round-trip {'OK' if roundtrip else 'FAIL'}",
        "",
        "## Sample",
        "",
        "```text",
        sample.decode("utf-8", "replace"),
        "```",
        "",
        "## Read",
        "",
        "- The model predicts every next token over the parsed stream; span",
        "  tokens expand to their bytes, so generation decodes end-to-end.",
        "- val bits/byte is the code length of the test under this variant;",
        "  it is not the charged compression metric (that is `literal-lm`).",
        "- Compare the pack variant against the byte-only control at the same",
        "  params, data, and steps. One variable: the vocabulary.",
        "",
        f"Took {secs:.0f} s on one GPU.",
        "",
    ]
    text = "\n".join(lines)
    cml.write_text(cml.REPORTS / f"STRUCT-LM{tag}.md", text)
    cml.write_json(
        cml.REPORTS / f"struct-lm{tag}.json",
        {
            "pack": str(pack_path),
            "spans": len(units),
            "byte_only": byte_only,
            "params": sum(p.numel() for p in model.parameters()),
            "train_tokens": len(tr_ids),
            "test_tokens": len(te_ids),
            "val_bits_per_token": total_bits / max(len(te_ids), 1),
            "val_bits_per_byte": total_bits / n,
            "roundtrip": roundtrip,
            "digest": digest,
            "seconds": secs,
            "seed": seed,
        },
    )
    print(text)
    return 0
