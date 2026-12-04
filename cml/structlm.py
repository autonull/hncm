"""Structural LM: a generative LM over a shipped pack vocabulary.

The stream is a greedy longest-match parse of bytes.  Each pack span is one
token; each unmatched byte is one byte token.  The model predicts every next
token (spans and bytes), so it trains and generates end-to-end.  A span token
expands deterministically to its bytes, so generated streams decode to text.

Two heads are available.  The flat head is one softmax over spans + bytes.
The factorized head decides span-vs-byte first, then the symbol, which makes
the structural decision explicit and keeps the two distributions separate.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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


def pack_embedding(weight: torch.Tensor, units: tuple[bytes, ...]) -> torch.Tensor:
    """Seed span rows from the mean of their constituent byte rows."""
    nspans = len(units)
    out = weight.new_zeros(nspans + weight.shape[0], weight.shape[1])
    out[nspans:] = weight
    for i, unit in enumerate(units):
        out[i] = weight[list(unit)].mean(0)
    return out


def nested(
    logits: torch.Tensor,
    targets: torch.Tensor,
    n_model: int,
    n_eval: int,
    n_bytes: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restrict a model's logits to a nested eval pack and remap targets."""
    is_byte = targets >= n_eval
    target = torch.where(is_byte, n_model + (targets - n_eval), targets)
    keep = torch.cat((torch.arange(n_eval), torch.arange(n_model, n_model + n_bytes)))
    return logits[..., keep], target


def freeze_trunk(model: nn.Module) -> None:
    """Freeze θ; only the embedding/head (ψ) is writable."""
    for name, param in model.named_parameters():
        param.requires_grad = name == "tok.weight"


def split_text(raw: bytes, test_bytes: int) -> tuple[bytes, bytes]:
    """Hold out the tail; cap the holdout at one tenth of the stream."""
    n = min(test_bytes, max(1, len(raw) // 10))
    return raw[:-n], raw[-n:]


def byte_stream(data: bytes) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).astype(np.int64))


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = int(d * 8 / 3 / 8) * 8
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ModernBlock(nn.Module):
    """Pre-RMSNorm attention plus a SwiGLU MLP."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.mlp = SwiGLU(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (b, t, self.heads, d // self.heads)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class RopeBlock(nn.Module):
    """Pre-LN attention with rotary positions and residual dropout."""

    def __init__(self, d: int, heads: int, seq: int, p: float):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(p)
        inv = 1.0 / (10000 ** (torch.arange(0, d // heads, 2).float() / (d // heads)))
        emb = torch.cat((torch.outer(torch.arange(seq).float(), inv),) * 2, -1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (b, t, self.heads, d // self.heads)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        cos, sin = self.cos[:t].to(q.dtype), self.sin[:t].to(q.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class RopeTrunk(nn.Module):
    """Same interface as cml.Trunk with rotary positions."""

    def __init__(self, vocab: int, d: int, layers: int, heads: int, seq: int, p: float):
        super().__init__()
        self.seq = seq
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(RopeBlock(d, heads, seq, p) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.tok.weight, std=0.02)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok(x)
        for block in self.blocks:
            h = block(h)
        return self.ln(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.hidden(x), self.tok.weight)


class DropBlock(nn.Module):
    """Standard pre-LN block with residual dropout."""

    def __init__(self, d: int, heads: int, p: float):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (b, t, self.heads, d // self.heads)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class DropTrunk(nn.Module):
    """Same interface as cml.Trunk with residual dropout."""

    def __init__(self, vocab: int, d: int, layers: int, heads: int, seq: int, p: float):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(DropBlock(d, heads, p) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pos.num_embeddings:
            raise ValueError("sequence is longer than the position table")
        h = self.tok(x) + self.pos.weight[: x.size(1)]
        h = self.drop(h)
        for block in self.blocks:
            h = block(h)
        return self.ln(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.hidden(x), self.tok.weight)


class ModernTrunk(nn.Module):
    """Same interface as cml.Trunk with modern blocks and a tied head."""

    def __init__(self, vocab: int, d: int, layers: int, heads: int, seq: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(ModernBlock(d, heads) for _ in range(layers))
        self.ln = RMSNorm(d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pos.num_embeddings:
            raise ValueError("sequence is longer than the position table")
        h = self.tok(x) + self.pos.weight[: x.size(1)]
        for block in self.blocks:
            h = block(h)
        return self.ln(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.hidden(x), self.tok.weight)


class FactorLM(nn.Module):
    """Causal body plus a span-vs-byte gate and two symbol heads."""

    def __init__(
        self, vocab: int, nspans: int, d: int, layers: int, heads: int, seq: int
    ):
        super().__init__()
        self.body = cml.Trunk(vocab, d, layers, heads, seq)
        self.kind = nn.Linear(d, 2, bias=False)
        self.span_head = nn.Linear(d, nspans, bias=False)
        self.byte_head = nn.Linear(d, 256, bias=False)

    def heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body.hidden(x)
        return self.kind(h), self.span_head(h), self.byte_head(h)


def token_ce(
    model: nn.Module, x: torch.Tensor, nspans: int, factor: bool
) -> torch.Tensor:
    """Per-target-token cross entropy in nats."""
    inp, tgt = x[:, :-1], x[:, 1:]
    if not factor:
        logits = model(inp)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            reduction="none",
        ).reshape(tgt.shape)
    itype, ispan, ibyte = model.heads(inp)
    is_byte = tgt >= nspans
    ce_type = F.cross_entropy(
        itype.reshape(-1, 2), is_byte.reshape(-1).long(), reduction="none"
    ).reshape(tgt.shape)
    span_t = torch.where(is_byte, torch.zeros_like(tgt), tgt)
    byte_t = torch.where(is_byte, tgt - nspans, torch.zeros_like(tgt))
    ce_span = F.cross_entropy(
        ispan.reshape(-1, nspans), span_t.reshape(-1), reduction="none"
    ).reshape(tgt.shape)
    ce_byte = F.cross_entropy(
        ibyte.reshape(-1, 256), byte_t.reshape(-1), reduction="none"
    ).reshape(tgt.shape)
    return ce_type + torch.where(is_byte, ce_byte, ce_span)


def train(
    model: nn.Module,
    wins: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
    nspans: int,
    factor: bool,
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
            loss = token_ce(model, x, nspans, factor).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    return time.time() - started


def bits(
    model: nn.Module,
    ids: torch.Tensor,
    seq: int,
    batch: int,
    nspans: int,
    factor: bool,
) -> float:
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x in wins.split(batch):
            x = x.cuda()
            ce = token_ce(model, x, nspans, factor)
            total += float(ce.double().sum()) / math.log(2)
    return total


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt: bytes,
    units: tuple[bytes, ...],
    seq: int,
    max_new: int,
    temperature: float,
    top_k: int,
    byte_only: bool,
    factor: bool,
) -> bytes:
    model.eval()
    nspans = len(units)
    ids = byte_stream(prompt) if byte_only else encode(prompt, units)
    out = ids.tolist()
    for _ in range(max_new):
        ctx = torch.tensor(out[-seq:], dtype=torch.long).cuda()[None]
        if factor:
            h = model.body.hidden(ctx)[0, -1].float()
            ptype = torch.softmax(model.kind(h) / max(temperature, 1e-6), -1)
            is_byte = int(torch.multinomial(ptype, 1))
            head = model.byte_head(h) if is_byte else model.span_head(h)
            logits = head / max(temperature, 1e-6)
            off = nspans if is_byte else 0
        else:
            logits = model(ctx)[0, -1].float() / max(temperature, 1e-6)
            off = 0
        if top_k > 0:
            cut = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits[logits < cut] = float("-inf")
        nxt = int(torch.multinomial(torch.softmax(logits, -1), 1)) + off
        out.append(nxt)
    return bytes(out) if byte_only else decode(out, units)


def induce(
    corpus_name: str = "enwik8_100m",
    train_bytes: int = 100_000_000,
    test_bytes: int = 10_000_000,
    units: int = 256,
    min_count: int = 16,
    out: Path = Path("runs/a02-256-text"),
) -> int:
    """Induce a text pack on the train split; the tail is the test."""
    raw = cml.corpus_bytes(corpus_name)
    train, test = split_text(raw, test_bytes)
    cfg = cml.Config(
        corpus=corpus_name,
        stream_bytes=len(raw),
        val_bytes=len(test),
        dict_size=units,
        min_count=min_count,
    )
    pack, size, _ = cml.load_pack(cfg, train[:train_bytes], out)
    print(
        f"struct-pack: {len(pack.entries)} spans / {size:,} B; "
        f"train {min(len(train), train_bytes):,} B / test {len(test):,} B; {out}",
        flush=True,
    )
    return 0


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
    factor: bool = False,
    modern: bool = False,
    dropout: float = 0.0,
    rope: bool = False,
    init: Path | None = None,
    freeze: bool = False,
    corpus_name: str = "code",
) -> int:
    torch.manual_seed(seed)
    units = tuple(e.data for e in cml.read_pack(pack_path))
    nspans = len(units)
    if corpus_name == "code":
        corpus = cml.code_scale_corpus(48_000_000)
        train_data = corpus.train[:train_bytes]
        test_data = corpus.test[:test_bytes]
    else:
        train_data, test_data = split_text(cml.corpus_bytes(corpus_name), test_bytes)
        train_data = train_data[:train_bytes]
    tr_ids = byte_stream(train_data) if byte_only else encode(train_data, units)
    te_ids = byte_stream(test_data) if byte_only else encode(test_data, units)
    seq = max(2, min(seq, tr_ids.numel() - 1))
    vocab = 256 if byte_only else nspans + 256
    wins = cml.windows(tr_ids, seq)
    if factor:
        model = FactorLM(vocab, nspans, d, layers, heads, seq, modern, dropout)
    elif rope:
        model = RopeTrunk(vocab, d, layers, heads, seq, dropout)
    elif modern:
        model = ModernTrunk(vocab, d, layers, heads, seq)
    elif dropout > 0:
        model = DropTrunk(vocab, d, layers, heads, seq, dropout)
    else:
        model = cml.Trunk(vocab, d, layers, heads, seq)
    if init is not None:
        base = torch.load(init / "model.pt", map_location="cpu", weights_only=False)
        cfg = base["cfg"]
        if not cfg.get("byte_only"):
            raise SystemExit("struct-lm --init: the base run must be byte-only")
        arch = (cfg["d"], cfg["layers"], cfg["heads"], cfg["seq"])
        if arch != (d, layers, heads, seq):
            raise SystemExit("struct-lm --init: pass the base d/layers/heads/seq")
        if factor or modern or rope or dropout:
            raise SystemExit("struct-lm --init: the plain flat trunk only")
        fresh = dict(model.state_dict())
        for key, value in base["state"].items():
            fresh[key] = pack_embedding(value, units) if key == "tok.weight" else value
        model.load_state_dict(fresh)
    if freeze:
        freeze_trunk(model)
    model = model.cuda()
    label = "bytes" if byte_only else f"pack-{nspans}+bytes"
    win = "factor" if factor else "flat"
    win += "+modern" if modern else ""
    win += f"+drop{dropout:g}" if dropout > 0 else ""
    win += "+rope" if rope else ""
    print(
        f"struct-lm: {label}, {win} head, {len(tr_ids):,} train / "
        f"{len(te_ids):,} test tokens, vocab {vocab}",
        flush=True,
    )
    secs = train(model, wins, steps, batch, lr, nspans, factor)
    total_bits = bits(model, te_ids, seq, batch, nspans, factor)
    n = max(len(test_data), 1)
    roundtrip = decode(te_ids, units) == test_data if not byte_only else True
    digest = hashlib.sha256(test_data).hexdigest()
    sample = generate(
        model,
        prompt,
        units,
        seq,
        max_new,
        temperature,
        top_k,
        byte_only,
        factor,
    )
    if tag:
        run_dir = cml.RUNS / f"struct-lm-{tag}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "pack": str(pack_path),
            "units": None if byte_only else nspans,
            "d": d,
            "layers": layers,
            "heads": heads,
            "seq": seq,
            "byte_only": byte_only,
            "factor": factor,
            "modern": modern,
            "dropout": dropout,
            "rope": rope,
            "prompt": prompt.decode("utf-8", "replace"),
            "seed": seed,
            "init": str(init) if init is not None else None,
            "freeze": freeze,
            "corpus": corpus_name,
        }
        torch.save({"cfg": cfg, "state": model.state_dict()}, run_dir / "model.pt")
        cml.write_json(run_dir / "config.json", cfg)
        (run_dir / "sample.txt").write_bytes(sample)
    lines = [
        "# Structural LM: pack-token generation",
        "",
        f"- pack `{pack_path}`: {nspans:,} spans; vocab {vocab}",
        f"- corpus `{corpus_name}`: train {len(train_data):,} B / test {n:,} B",
        f"- {'byte-only control' if byte_only else 'span + byte tokens'}, "
        f"{win} head, d{d} x {layers} x {heads}, seq {seq}, batch {batch}, "
        f"{steps} steps, seed {seed}",
        f"- train {len(train_data):,} B / {len(tr_ids):,} tokens; "
        f"test {n:,} B / {len(te_ids):,} tokens",
        "",
        "| variant | head | params | val bits/token | val bits/byte | seconds |",
        "|---|---|---:|---:|---:|---:|",
        f"| {label} | {win} | {sum(p.numel() for p in model.parameters()):,} | "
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
        "- The factorized head predicts span-vs-byte first, then the symbol,",
        "  so the structural decision is explicit.",
        "- val bits/byte is the code length of the test under this variant;",
        "  it is not the charged compression metric (that is `literal-lm`).",
        "",
        f"Took {secs:.0f} s on one GPU.",
        "",
    ]
    if freeze:
        lines.insert(3, "- selector fit: trunk frozen; embedding/head trains")
    if init is not None:
        lines.insert(3, f"- installed from `{init}`: span rows seeded from bytes")
    text = "\n".join(lines)
    cml.write_text(cml.REPORTS / f"STRUCT-LM{tag}.md", text)
    cml.write_json(
        cml.REPORTS / f"struct-lm{tag}.json",
        {
            "pack": str(pack_path),
            "spans": nspans,
            "byte_only": byte_only,
            "factor": factor,
            "modern": modern,
            "dropout": dropout,
            "rope": rope,
            "params": sum(p.numel() for p in model.parameters()),
            "train_tokens": len(tr_ids),
            "test_tokens": len(te_ids),
            "val_bits_per_token": total_bits / max(len(te_ids), 1),
            "val_bits_per_byte": total_bits / n,
            "roundtrip": roundtrip,
            "digest": digest,
            "seconds": secs,
            "seed": seed,
            "init": str(init) if init is not None else None,
            "freeze": freeze,
            "corpus": corpus_name,
        },
    )
    print(text)
    return 0
