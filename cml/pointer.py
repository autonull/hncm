"""M3: the pointer head.  Capacity lives in the installed lexicon, not the weights.

The model reads spans by content: a tiny byte encoder turns each installed unit
into `e_c`, and the pointer scores `(W_q h_t) · e_c`.  A new entry costs zero
parameters; install is a forward pass over its bytes.  The coder's alphabet is
the active pack plus one escape; a literal byte is coded by the byte head.

Training windows are 256 elements.  Encoding and decoding both use the same
incremental `block_step` path, so the arithmetic coder sees identical floats on
both sides.  Window boundaries reset the cache; the first element of a window
has a uniform prior.
"""

from __future__ import annotations

import ast

import json
import math
import os
import random
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import codec
from cml import Block, KV, block_step

BYTE = 256
SEQ = 256


@dataclass(frozen=True, slots=True)
class PointerConfig:
    d: int = 256
    layers: int = 6
    heads: int = 8
    seq: int = SEQ
    active: int = 256
    steps: int = 300
    batch: int = 32
    lr: float = 3e-4
    seed: int = 0
    span: str = "content"  # content | ngram
    head: str = "gate"  # gate | joint
    buckets: int = 4096


def span_inputs(
    spans: list[bytes], device: str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad spans once; the pack is static, so this is not rebuilt per step."""
    width = max((len(s) for s in spans), default=1)
    x = torch.zeros((len(spans), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(spans), width), dtype=dtype, device=device)
    for i, span in enumerate(spans):
        x[i, : len(span)] = torch.frombuffer(bytearray(span), dtype=torch.uint8)
        mask[i, : len(span)] = 1
    return x, mask


def _fnv(gram: bytes, buckets: int) -> int:
    h = 2166136261
    for byte in gram:
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return h % buckets


def gram_inputs(
    spans: list[bytes], device: str, dtype: torch.dtype, buckets: int, n: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Character n-grams, hashed to buckets; content-addressed and transferable."""
    grams = []
    for span in spans:
        padded = b"\x00" + span + b"\x00"
        if len(padded) < n:
            padded += b"\x00" * (n - len(padded))
        grams.append(
            [_fnv(padded[i : i + n], buckets) for i in range(len(padded) - n + 1)]
        )
    width = max((len(g) for g in grams), default=1)
    x = torch.zeros((len(grams), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(grams), width), dtype=dtype, device=device)
    for i, g in enumerate(grams):
        x[i, : len(g)] = torch.tensor(g, dtype=torch.long, device=device)
        mask[i, : len(g)] = 1
    return x, mask


class SpanEncoder(nn.Module):
    """`e_c = Enc(bytes_c)`: a 2-layer byte encoder, pooled over the span."""

    def __init__(self, d: int = 256, w: int = 64):
        super().__init__()
        self.emb = nn.Embedding(BYTE, w)
        self.pos = nn.Embedding(16, w)
        self.fc1 = nn.Linear(w, w)
        self.fc2 = nn.Linear(w, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def prepare(self, spans: list[bytes], device: str, dtype: torch.dtype):
        return span_inputs(spans, device, dtype)

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e = self.emb(x) + self.pos.weight[: x.size(1)]
        e = e * mask[..., None]
        z = e.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.fc2(F.gelu(self.fc1(z)))


class NgramEncoder(nn.Module):
    """A hashed n-gram encoder: no per-entry parameters, install is a hash."""

    def __init__(self, d: int = 256, w: int = 64, buckets: int = 4096):
        super().__init__()
        self.emb = nn.Embedding(buckets, w)
        self.fc = nn.Linear(w, d)
        nn.init.normal_(self.emb.weight, std=0.02)

    def prepare(self, spans: list[bytes], device: str, dtype: torch.dtype):
        return gram_inputs(spans, device, dtype, self.emb.num_embeddings)

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e = self.emb(x) * mask[..., None]
        z = e.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.fc(F.gelu(z))


class PointerLM(nn.Module):
    def __init__(self, cfg: PointerConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.span == "ngram":
            self.encoder: nn.Module = NgramEncoder(cfg.d, buckets=cfg.buckets)
        else:
            self.encoder = SpanEncoder(cfg.d)
        self.pos = nn.Embedding(cfg.seq, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg.d, cfg.heads) for _ in range(cfg.layers))
        self.ln = nn.LayerNorm(cfg.d)
        self.wq = nn.Linear(cfg.d, cfg.d, bias=False)
        self.byte = nn.Embedding(BYTE, cfg.d)
        self.gate = nn.Linear(cfg.d, 1) if cfg.head == "gate" else None
        nn.init.normal_(self.pos.weight, std=0.02)
        nn.init.normal_(self.wq.weight, std=0.02)
        nn.init.normal_(self.byte.weight, std=0.02)
        self._key: tuple | None = None
        self._spans: tuple[torch.Tensor, torch.Tensor] | None = None

    def embeddings(self, units: tuple[bytes, ...], device: str) -> torch.Tensor:
        dtype = next(self.encoder.parameters()).dtype
        key = (units, device, dtype)
        if key != self._key:
            self._spans = self.encoder.prepare(list(units), device, dtype)
            self._key = key
        assert self._spans is not None
        return self.encoder.embed(*self._spans)

    def _inputs(self, ids: torch.Tensor, e_u: torch.Tensor) -> torch.Tensor:
        k = e_u.size(0)
        byte = self.byte((ids - k).clamp(min=0))
        if not k:
            return byte
        span = ids < k
        unit = e_u[ids.clamp(max=k - 1)]
        return torch.where(span[..., None], unit, byte)

    def forward(self, ids: torch.Tensor, units: tuple[bytes, ...]) -> tuple:
        b, t = ids.shape
        e_u = self.embeddings(units, ids.device)
        x = self._inputs(ids, e_u) + self.pos.weight[:t]
        h = x
        for block in self.blocks:
            h = block(h)
        h = self.ln(h)
        ptr = self.wq(h) @ e_u.T
        byte = h @ self.byte.weight.T
        if self.cfg.head == "joint":
            return torch.cat((ptr, byte), -1), None, None
        assert self.gate is not None
        return ptr, self.gate(h).squeeze(-1), byte


def _windows(elements: np.ndarray, seq: int, batch: int, rng: np.random.Generator):
    starts = rng.integers(0, len(elements) - seq - 1, size=batch)
    x = np.stack([elements[i : i + seq] for i in starts])
    y = np.stack([elements[i + 1 : i + seq + 1] for i in starts])
    return torch.as_tensor(x), torch.as_tensor(y)


def _loss(model: PointerLM, x: torch.Tensor, y: torch.Tensor, units: tuple[bytes, ...]):
    logits, gate, byte = model(x, units)
    if model.cfg.head == "joint":
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    k = len(units)
    span = y < k
    loss = F.binary_cross_entropy_with_logits(gate, span.float())
    if bool(span.any()):
        loss = loss + F.cross_entropy(logits[span], y[span])
    lit = ~span
    if bool(lit.any()):
        loss = loss + F.cross_entropy(byte[lit], y[lit] - k)
    return loss


def _checkpoint_key(cfg: PointerConfig) -> tuple:
    return (
        cfg.d,
        cfg.layers,
        cfg.heads,
        cfg.seq,
        cfg.active,
        cfg.span,
        cfg.head,
        cfg.buckets,
    )


def _save_train(
    path: Path,
    step: int,
    model: PointerLM,
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
    losses: list[float],
    cfg: PointerConfig,
    seconds: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "step": step,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "rng": rng.bit_generator.state,
        "losses": losses,
        "cfg": cfg,
        "seconds": seconds,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def _load_train(
    path: Path | None,
    cfg: PointerConfig,
    device: str,
) -> dict | None:
    if path is None or not path.exists():
        return None
    try:
        data = torch.load(path, map_location=device, weights_only=False)
        old = data["cfg"]
        if _checkpoint_key(old) != _checkpoint_key(cfg):
            return None
        return data
    except RuntimeError, KeyError, ValueError, EOFError:
        return None


def train_pointer(
    elements: np.ndarray,
    units: tuple[bytes, ...],
    cfg: PointerConfig,
    device: str = "cuda",
    checkpoint: Path | None = None,
    every: int = 500,
) -> tuple[PointerLM, list[float]]:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    model = PointerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)
    rng = np.random.default_rng(cfg.seed)
    losses: list[float] = []
    start = 0
    elapsed = 0.0
    state = _load_train(checkpoint, cfg, device)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        losses = list(state["losses"])
        start = int(state["step"]) + 1
        elapsed = float(state.get("seconds", 0.0))
        print(f"  pointer resume {start}/{cfg.steps}", flush=True)
    t0 = time.perf_counter() - elapsed
    for step in range(start, cfg.steps):
        x, y = _windows(elements, cfg.seq, cfg.batch, rng)
        loss = _loss(model, x.to(device), y.to(device), units)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == cfg.steps - 1:
            print(
                f"  pointer step {step:4d} loss {float(loss.detach()):.3f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        if checkpoint is not None and (
            (step + 1) % every == 0 or step == cfg.steps - 1
        ):
            _save_train(
                checkpoint,
                step,
                model,
                opt,
                rng,
                losses,
                cfg,
                time.perf_counter() - t0,
            )
    return model, losses


def pack_streams(
    train: bytes,
    full_units: tuple[bytes, ...],
    active: int = 256,
    packs: int = 4,
    min_count: int = 16,
    cap: int = 16,
) -> list[tuple[np.ndarray, tuple[bytes, ...]]]:
    """The full pack plus `packs` disjoint chunk packs; each is one parse."""
    full = codec.Lexicon(full_units[:active])
    streams = [(elements(train, full), full.units)]
    bounds = np.linspace(0, len(train), packs + 1).astype(int)
    for i in range(packs):
        chunk = train[bounds[i] : bounds[i + 1]]
        lex = codec.build_lexicon(chunk, 8192, min_count, cap)
        units = lex.units[:active]
        streams.append((elements(chunk, codec.Lexicon(units)), units))
    return streams


def train_pointer_streams(
    streams: list[tuple[np.ndarray, tuple[bytes, ...]]],
    cfg: PointerConfig,
    device: str = "cuda",
    full_every: int = 2,
    checkpoint: Path | None = None,
    every: int = 500,
) -> tuple[PointerLM, list[float]]:
    """Rotate parses; the full pack keeps half the steps, chunks take the rest."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    model = PointerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)
    rng = np.random.default_rng(cfg.seed)
    losses: list[float] = []
    start = 0
    elapsed = 0.0
    state = _load_train(checkpoint, cfg, device)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        losses = list(state["losses"])
        start = int(state["step"]) + 1
        elapsed = float(state.get("seconds", 0.0))
        print(f"  pointer resume {start}/{cfg.steps}", flush=True)
    t0 = time.perf_counter() - elapsed
    n = len(streams)
    for step in range(start, cfg.steps):
        if n > 1 and full_every and step % full_every == 0:
            idx = 0
        elif full_every:
            idx = 1 + (step // full_every) % (n - 1)
        else:
            idx = step % n
        els, units = streams[idx]
        x, y = _windows(els, cfg.seq, cfg.batch, rng)
        loss = _loss(model, x.to(device), y.to(device), units)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == cfg.steps - 1:
            print(
                f"  pointer step {step:4d} pack {idx} loss "
                f"{float(loss.detach()):.3f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        if checkpoint is not None and (
            (step + 1) % every == 0 or step == cfg.steps - 1
        ):
            _save_train(
                checkpoint,
                step,
                model,
                opt,
                rng,
                losses,
                cfg,
                time.perf_counter() - t0,
            )
    return model, losses


@torch.no_grad()
def eval_bpb(
    model: PointerLM, data: bytes, lex: codec.Lexicon, seq: int = 256
) -> dict[str, float]:
    """Teacher-forced payload bpb on one pack; header excluded."""
    els = elements(data, lex)
    k = len(lex.units)
    model.eval()
    total = 0.0
    nbytes = 0
    spans = 0
    n = 0
    for a in range(0, len(els), seq):
        chunk = els[a : a + seq]
        t = len(chunk) - 1
        if t <= 0:
            break
        ids = (
            torch.as_tensor(chunk[:-1]).view(1, -1).to(next(model.parameters()).device)
        )
        y = torch.as_tensor(chunk[1:]).to(ids.device)
        logits, gate, byte = model(ids, lex.units)
        span = y < k
        if model.cfg.head == "joint":
            nll = -torch.log2(
                torch.softmax(logits.view(-1, k + BYTE), -1)
                .gather(1, y.view(-1, 1))
                .squeeze(1)
                .clamp_min(1e-12)
            )
        else:
            gate = gate.view(-1)
            ptr = logits.view(t, -1)
            byte = byte.view(t, -1)
            g = -torch.log2(torch.sigmoid(gate).clamp_min(1e-9))
            e = -torch.log2((1 - torch.sigmoid(gate)).clamp_min(1e-9))
            nll = torch.where(span, g, e)
            if bool(span.any()):
                nll[span] += -torch.log2(
                    torch.softmax(ptr[span], -1)
                    .gather(1, y[span, None])
                    .squeeze(1)
                    .clamp_min(1e-12)
                )
            if bool((~span).any()):
                nll[~span] += -torch.log2(
                    torch.softmax(byte[~span], -1)
                    .gather(1, (y[~span] - k)[:, None])
                    .squeeze(1)
                    .clamp_min(1e-12)
                )
        total += float(nll.sum())
        spans += int(span.sum())
        n += t
        for elem in y.tolist():
            nbytes += len(lex.units[elem]) if elem < k else 1
    return {
        "payload_bpb": total / max(nbytes, 1),
        "bits": total,
        "nbytes": nbytes,
        "span_frac": spans / max(n, 1),
    }


def elements(data: bytes, lex: codec.Lexicon) -> np.ndarray:
    parse, _ = codec.greedy_parse(data, lex)
    k = len(lex.units)
    return np.asarray([s if s >= 0 else k - 1 - s for s in parse], dtype=np.int64)


@torch.no_grad()
def eval_topk(
    model: PointerLM,
    data: bytes,
    lex: codec.Lexicon,
    seq: int = 256,
    ks: tuple[int, ...] = (1, 4, 8),
) -> dict:
    """Exact-unit recall over the installed lexicon, byte-weighted."""
    els = elements(data, lex)
    k = len(lex.units)
    device = next(model.parameters()).device
    model.eval()
    hits = {n: 0 for n in ks}
    covered = {n: 0 for n in ks}
    spans = span_bytes = 0
    for a in range(0, len(els) - 1, seq):
        chunk = els[a : a + seq]
        t = len(chunk) - 1
        if t <= 0:
            break
        ids = torch.as_tensor(chunk[:-1]).view(1, -1).to(device)
        y = torch.as_tensor(chunk[1:]).to(device)
        logits, _, _ = model(ids, lex.units)
        ptr = logits.view(t, -1)[:, :k]
        span = y < k
        if not bool(span.any()):
            continue
        order = ptr[span].argsort(dim=-1, descending=True)
        for row, tid in enumerate(y[span].tolist()):
            width = len(lex.units[tid])
            spans += 1
            span_bytes += width
            rank = order[row].tolist()
            for n in ks:
                if tid in rank[:n]:
                    hits[n] += 1
                    covered[n] += width
    return {
        "units": k,
        "spans": spans,
        "span_bytes": span_bytes,
        "topk": {
            n: {
                "unweighted": hits[n] / max(spans, 1),
                "byte": covered[n] / max(span_bytes, 1),
            }
            for n in ks
        },
    }


def _cdf(q: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(q)))


def _uniform(n: int) -> np.ndarray:
    return _cdf(np.ones(n, dtype=np.int64))


def _cache(model: PointerLM, device: str, batch: int = 1) -> list[KV]:
    heads = model.blocks[0].heads
    d = model.cfg.d
    shape = (batch, heads, 0, d // heads)
    return [
        KV(torch.empty(shape, device=device), torch.empty(shape, device=device))
        for _ in model.blocks
    ]


class PointerCodec:
    """Encode/decode with the trained pointer; both sides step identically.

    Windows are grouped in batches of `batch`: each group is one segment per
    window, and both sides run the same batched step at each position, so the
    coded floats agree exactly.  The payload carries one (units, bytes) pair
    per window segment; `shared` charges it with the header.
    """

    def __init__(
        self,
        model: PointerLM,
        lex: codec.Lexicon,
        device: str = "cuda",
        adaptive_bytes: bool = False,
        half: bool = False,
        batch: int = 32,
    ):
        self.model = model.eval()
        if half:
            self.model = self.model.half()
        self.lex = lex
        self.k = len(lex.units)
        self.seq = model.cfg.seq
        self.device = device
        self.adaptive = adaptive_bytes
        self.batch = batch
        self.emb = model.embeddings(lex.units, device)
        self.joint = model.cfg.head == "joint"
        self.first = _uniform(self.k + BYTE if self.joint else self.k + 1)
        self.bytes = _uniform(BYTE)

    @torch.no_grad()
    def _step(
        self, cache: list[KV], prev: torch.Tensor, pos: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Feed one element per row; return quantised unit, byte and gate CDFs."""
        h = (
            self.model._inputs(prev, self.emb)
            + self.model.pos.weight[min(pos, self.seq - 1)]
        )
        for block, kv in zip(self.model.blocks, cache):
            h = block_step(block, h, kv)
        h = self.model.ln(h)
        h1 = h[:, 0]
        ptr = (self.model.wq(h) @ self.emb.T)[:, 0]
        if self.joint:
            logits = torch.cat((ptr, h1 @ self.model.byte.weight.T), -1)
            q = torch.softmax(logits, -1).float()
            q = torch.clamp(torch.round(q * codec.QUANT), min=1).to(torch.int64)
            return q.cpu().numpy(), None, None
        gate = torch.sigmoid(self.model.gate(h))[:, 0, 0]
        p = torch.softmax(ptr, -1) * gate[:, None]
        q = torch.cat((p, (1 - gate)[:, None]), 1)
        q = torch.clamp(torch.round(q.float() * codec.QUANT), min=1).to(torch.int64)
        bq = torch.softmax(h1 @ self.model.byte.weight.T, -1)
        bq = torch.clamp(torch.round(bq.float() * codec.QUANT), min=1).to(torch.int64)
        return (
            q.cpu().numpy(),
            bq.cpu().numpy(),
            gate.cpu().numpy(),
        )

    @torch.no_grad()
    def _feed(self, cache: list[KV], elem: int, pos: int) -> torch.Tensor:
        ids = torch.tensor([[elem]], device=self.device, dtype=torch.long)
        x = (
            self.model._inputs(ids, self.emb)
            + self.model.pos.weight[min(pos, self.seq - 1)]
        )
        h = x
        for block, kv in zip(self.model.blocks, cache):
            h = block_step(block, h, kv)
        return self.model.ln(h)

    @torch.no_grad()
    def _probs(self, h: torch.Tensor) -> tuple[np.ndarray, np.ndarray | None]:
        h1 = h[:, 0]
        ptr = (self.model.wq(h) @ self.emb.T)[:, 0]
        if self.joint:
            logits = torch.cat((ptr, h1 @ self.model.byte.weight.T), -1)
            q = torch.softmax(logits, -1).float()
            q = torch.clamp(torch.round(q * codec.QUANT), min=1).to(torch.int64)
            return q[0].cpu().numpy(), None
        gate = torch.sigmoid(self.model.gate(h))[:, 0, 0]
        p = torch.softmax(ptr, -1) * gate[:, None]
        q = torch.cat((p, (1 - gate)[:, None]), 1)
        q = torch.clamp(torch.round(q.float() * codec.QUANT), min=1).to(torch.int64)
        bq = torch.softmax(h1 @ self.model.byte.weight.T, -1)
        bq = torch.clamp(torch.round(bq.float() * codec.QUANT), min=1).to(torch.int64)
        return q[0].cpu().numpy(), bq[0].cpu().numpy()

    @staticmethod
    def _cost(cdf: np.ndarray, sym: int) -> float:
        return -math.log2((cdf[sym + 1] - cdf[sym]) / cdf[-1])

    @staticmethod
    def _cands(trie: dict, data: bytes, i: int) -> list[tuple[int, int]]:
        node = trie
        out = []
        for j in range(i, min(len(data), i + 16)):
            node = node.get(data[j])
            if node is None:
                break
            hit = node.get("#")
            if hit is not None:
                out.append((hit, j - i + 1))
        return out

    @staticmethod
    def _cums(q: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (np.zeros((q.shape[0], 1), dtype=np.int64), q.cumsum(1)), 1
        )

    def _code_byte(
        self,
        enc: codec.ArithEncoder,
        b: int,
        cdf: np.ndarray,
        arm: codec.ByteArm | None,
    ) -> None:
        if arm is None:
            enc.encode(int(cdf[b]), int(cdf[b + 1]), int(cdf[-1]))
        else:
            arm.encode_one(b, enc)

    def _take_byte(
        self, dec: codec.ArithDecoder, cdf: np.ndarray, arm: codec.ByteArm | None
    ) -> int:
        if arm is not None:
            return arm.decode_one(dec)
        target = dec.target(int(cdf[-1]))
        b = int(np.searchsorted(cdf, target, side="right")) - 1
        dec.update(int(cdf[b]), int(cdf[b + 1]), int(cdf[-1]))
        return b

    @torch.no_grad()
    def _encode_group(self, chunks: list[np.ndarray]) -> list[bytes]:
        b = len(chunks)
        lens = [len(c) for c in chunks]
        width = max(lens)
        ids = np.full((b, width), self.k, dtype=np.int64)
        for r, c in enumerate(chunks):
            ids[r, : len(c)] = c
        encs = [codec.ArithEncoder() for _ in range(b)]
        arms = [codec.ByteArm() for _ in range(b)] if self.adaptive else [None] * b
        for r in range(b):
            elem = int(ids[r, 0])
            c = self.first
            if self.joint:
                encs[r].encode(int(c[elem]), int(c[elem + 1]), int(c[-1]))
            else:
                sym = elem if elem < self.k else self.k
                encs[r].encode(int(c[sym]), int(c[sym + 1]), int(c[-1]))
                if elem >= self.k:
                    self._code_byte(encs[r], elem - self.k, self.bytes, arms[r])
        cache = _cache(self.model, self.device, b)
        for i in range(width - 1):
            prev = torch.as_tensor(ids[:, i], device=self.device).view(b, 1)
            q, bq, _ = self._step(cache, prev, i)
            cums = self._cums(q)
            if not self.joint:
                bq = self._cums(bq)
            for r in range(b):
                if i + 1 >= lens[r]:
                    continue
                elem = int(ids[r, i + 1])
                if self.joint:
                    encs[r].encode(
                        int(cums[r, elem]), int(cums[r, elem + 1]), int(cums[r, -1])
                    )
                else:
                    sym = elem if elem < self.k else self.k
                    encs[r].encode(
                        int(cums[r, sym]), int(cums[r, sym + 1]), int(cums[r, -1])
                    )
                    if elem >= self.k:
                        self._code_byte(encs[r], elem - self.k, bq[r], arms[r])
        return [e.finish() for e in encs]

    @torch.no_grad()
    def _decode_group(
        self, lens: list[int], segs: list[bytes]
    ) -> list[tuple[bytes, int, list[tuple[int, int, int]]]]:
        b = len(lens)
        width = max(lens)
        decs = [codec.ArithDecoder(s) for s in segs]
        arms = [codec.ByteArm() for _ in range(b)] if self.adaptive else [None] * b
        outs = [bytearray() for _ in range(b)]
        spans: list[list[tuple[int, int, int]]] = [[] for _ in range(b)]
        cache = _cache(self.model, self.device, b)
        prev = np.zeros(b, dtype=np.int64)
        for r in range(b):
            c = self.first
            target = decs[r].target(int(c[-1]))
            sym = int(np.searchsorted(c, target, side="right")) - 1
            decs[r].update(int(c[sym]), int(c[sym + 1]), int(c[-1]))
            start = len(outs[r])
            if self.joint:
                elem = sym
            else:
                elem = sym if sym < self.k else self.k
            if elem < self.k:
                outs[r] += self.lex.units[elem]
            else:
                byte = (
                    elem - self.k
                    if self.joint
                    else self._take_byte(decs[r], self.bytes, arms[r])
                )
                outs[r].append(byte)
                if not self.joint:
                    elem = self.k + byte
            prev[r] = elem
            spans[r].append((start, len(outs[r]), elem))
        for i in range(width - 1):
            t = torch.as_tensor(prev, device=self.device).view(b, 1)
            q, bq, _ = self._step(cache, t, i)
            cums = self._cums(q)
            if not self.joint:
                bq = self._cums(bq)
            for r in range(b):
                if i + 1 >= lens[r]:
                    continue
                total = int(cums[r, -1])
                target = decs[r].target(total)
                sym = int(np.searchsorted(cums[r], target, side="right")) - 1
                decs[r].update(int(cums[r, sym]), int(cums[r, sym + 1]), total)
                start = len(outs[r])
                if sym < self.k:
                    outs[r] += self.lex.units[sym]
                    elem = sym
                else:
                    byte = (
                        sym - self.k
                        if self.joint
                        else self._take_byte(decs[r], bq[r], arms[r])
                    )
                    outs[r].append(byte)
                    elem = self.k + byte
                prev[r] = elem
                spans[r].append((start, len(outs[r]), elem))
        return [(bytes(o), n, s) for o, n, s in zip(outs, lens, spans)]

    @torch.no_grad()
    def priced_elements(self, data: bytes) -> np.ndarray:
        """Choose unit vs byte by the model's own prices (r4 safe mode).

        This is only a proposal: the chosen ids are coded by the batched path,
        which is also what the decoder replays, so exactness is unchanged.
        """
        trie = codec.make_trie(self.lex.units)
        out: list[int] = []
        i = 0
        while i < len(data):
            cache = _cache(self.model, self.device)
            h = None
            for n in range(self.seq):
                if i >= len(data):
                    break
                cands = self._cands(trie, data, i)
                if h is None:
                    uid, ell = max(cands, key=lambda x: x[1]) if cands else (None, 0)
                    elem = uid if uid is not None else self.k + data[i]
                    i += ell if uid is not None else 1
                else:
                    q, bq = self._probs(h)
                    q = self._cums(q[None])[0]
                    if bq is not None:
                        bq = self._cums(bq[None])[0]
                    if bq is None:
                        byte = self._cost(q, self.k + data[i])
                    else:
                        byte = self._cost(q, self.k) + self._cost(bq, data[i])
                    best: tuple[float, int, int, float] | None = None
                    for uid, ell in cands:
                        cost = self._cost(q, uid)
                        per = cost / ell
                        if best is None or per < best[0]:
                            best = (per, uid, ell, cost)
                    if best is not None and best[3] <= byte * best[2]:
                        elem = best[1]
                        i += best[2]
                    else:
                        elem = self.k + data[i]
                        i += 1
                out.append(elem)
                if i < len(data) and n + 1 < self.seq:
                    h = self._feed(cache, elem, n)
        return np.asarray(out, dtype=np.int64)

    @staticmethod
    def _draw(
        cdf: np.ndarray, rng: np.random.Generator, temperature: float, top_k: int
    ) -> int:
        """Sample one index from a quantised CDF, with optional controls."""
        if temperature == 1.0 and not top_k:
            target = int(rng.integers(0, int(cdf[-1])))
            return int(np.searchsorted(cdf, target, side="right")) - 1
        p = np.diff(cdf).astype(np.float64)
        if temperature != 1.0:
            p = np.power(p, 1.0 / temperature)
        if top_k and top_k < p.size:
            keep = np.argpartition(p, -top_k)[-top_k:]
            mask = np.zeros_like(p)
            mask[keep] = 1.0
            p *= mask
        total = p.sum()
        p = np.ones_like(p) / p.size if total <= 0 else p / total
        return int(np.searchsorted(np.cumsum(p), rng.random(), side="right"))

    @torch.no_grad()
    def continuation(
        self,
        prompt: bytes,
        nbytes: int,
        seed: int = 0,
        temperature: float = 1.0,
        top_k: int = 0,
        copy_only: bool = False,
    ) -> tuple[bytes, list[tuple[int, int, str]]]:
        """Feed `prompt`, then sample; tag each span copy@offset or ~neural.

        The cache resets at every `seq` boundary, exactly as the coder does, so
        the sampled distribution is the one the decoder would see.
        """
        rng = np.random.default_rng(seed)
        cache = _cache(self.model, self.device)
        buf = [int(x) for x in elements(prompt, self.lex)[-(self.seq) :]]
        h = None
        pos = 0
        for elem in buf:
            h = self._feed(cache, elem, pos)
            pos += 1
        out = bytearray()
        tags: list[tuple[int, int, str]] = []
        offs = self.lex.offsets()
        ctx = max(1, self.seq // 2)
        while len(out) < nbytes:
            if pos >= self.seq:
                buf = buf[-ctx:]
                cache = _cache(self.model, self.device)
                h = None
                for i, elem in enumerate(buf):
                    h = self._feed(cache, elem, i)
                pos = len(buf)
            if h is None:
                c, bq = self.first, self.bytes
            else:
                q, bq = self._probs(h)
                c = self._cums(q[None])[0]
                if bq is not None:
                    bq = self._cums(bq[None])[0]
            if copy_only and self.k:
                c = c[: self.k + 1]
                bq = None
            sym = self._draw(c, rng, temperature, top_k)
            start = len(out)
            if self.k and sym < self.k:
                out += self.lex.units[sym]
                elem = sym
                tags.append((start, len(out), f"copy@{offs[sym]}"))
            else:
                if self.joint:
                    byte = sym - self.k if self.k else sym
                else:
                    byte = self._draw(bq, rng, temperature, top_k)
                out.append(byte)
                elem = self.k + byte
                tags.append((start, len(out), "~neural"))
            if len(out) >= nbytes:
                break
            buf.append(elem)
            h = self._feed(cache, elem, pos)
            pos += 1
        return bytes(out[:nbytes]), tags

    def sample(
        self,
        nbytes: int,
        seed: int = 0,
        temperature: float = 1.0,
        top_k: int = 0,
        copy_only: bool = False,
    ) -> bytes:
        """Generate bytes by sampling the joint head; the pack is the vocabulary."""
        return self.continuation(b"", nbytes, seed, temperature, top_k, copy_only)[0]

    def encode(self, data: bytes, parse: str = "greedy") -> bytes:
        els = (
            self.priced_elements(data)
            if parse == "priced"
            else elements(data, self.lex)
        )
        chunks = [els[a : a + self.seq] for a in range(0, len(els), self.seq)]
        segs = []
        for g in range(0, len(chunks), self.batch):
            segs.extend(self._encode_group(chunks[g : g + self.batch]))
        count = len(chunks)
        last = len(chunks[-1]) - 1 if chunks else 0
        if last >= self.seq:
            raise ValueError("pointer: bad last chunk")
        out = bytearray(struct.pack("<IH", count, last))
        for seg in segs:
            if len(seg) >= 1 << 16:
                raise ValueError("pointer: window frame too large")
            out += struct.pack("<H", len(seg))
        for seg in segs:
            out += seg
        return bytes(out)

    def decode(
        self,
        blob: bytes,
        nbytes: int | None = None,
        limit: int | None = None,
        trace: bool = False,
    ) -> bytes | tuple[bytes, list[tuple[int, int, int]]]:
        count, last = struct.unpack_from("<IH", blob, 0)
        if last >= self.seq:
            raise ValueError("pointer: bad last chunk")
        lens = []
        pos = 6
        for i in range(count):
            ell = struct.unpack_from("<H", blob, pos)[0]
            pos += 2
            n = self.seq if i < count - 1 else last + 1
            lens.append((n, ell))
        segs = []
        for _, ell in lens:
            segs.append(blob[pos : pos + ell])
            pos += ell
        out = bytearray()
        spans: list[tuple[int, int, int]] = []
        units = 0
        for g in range(0, count, self.batch):
            group = lens[g : g + self.batch]
            got = self._decode_group([n for n, _ in group], segs[g : g + self.batch])
            for chunk, n, chunk_spans in got:
                off = len(out)
                out += chunk
                units += n
                if trace:
                    spans.extend((a + off, b + off, s) for a, b, s in chunk_spans)
            if limit is not None and units >= limit:
                break
        if nbytes is not None and len(out) > nbytes:
            raise ValueError("pointer: overshot the frame length")
        if nbytes is not None and limit is None and len(out) != nbytes:
            raise ValueError("pointer: frame is short")
        if trace:
            return bytes(out), spans
        return bytes(out)


def save_model(
    path: Path, model: PointerLM, cfg: PointerConfig, losses: list[float]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "losses": losses}, path)


def load_model(path: Path, device: str = "cuda") -> PointerLM:
    data = torch.load(path, map_location=device, weights_only=False)
    old = data["cfg"]
    cfg = PointerConfig(
        **{
            f: getattr(old, f)
            for f in (
                "d",
                "layers",
                "heads",
                "seq",
                "active",
                "steps",
                "batch",
                "lr",
                "seed",
                "span",
                "head",
                "buckets",
            )
            if hasattr(old, f)
        }
    )
    model = PointerLM(cfg).to(device)
    model.load_state_dict(data["state"])
    return model


def load_losses(path: Path) -> list[float]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    return [float(x) for x in data.get("losses", [])]


def load_run(run: Path, device: str = "cuda") -> tuple[PointerLM, codec.Lexicon, dict]:
    """Load an installed pointer pack: model, lexicon, and run metrics."""
    metrics = json.loads((run / "metrics.json").read_text())
    lex = codec.Lexicon.from_blob((run / "lexicon.bin").read_bytes())
    retired = frozenset(metrics.get("retired") or ())
    if retired:
        lex = codec.Lexicon(lex.units, sha=lex.sha, retired=retired)
    return load_model(run / "model.pt", device), lex, metrics


def roundtrip(pc: PointerCodec, data: bytes) -> dict:
    """Encode and decode `data`; return exactness, copy fraction, B/decision."""
    parse, covered = codec.greedy_parse(data, pc.lex)
    blob = pc.encode(data)
    exact = pc.decode(blob, len(data)) == data
    decisions = len(parse)
    return {
        "bytes": len(data),
        "frame": len(blob),
        "exact": exact,
        "spans": sum(1 for s in parse if s >= 0),
        "copy_fraction": covered / max(len(data), 1),
        "decisions": decisions,
        "B_per_decision": len(data) / max(decisions, 1),
        "payload_bpb": 8 * len(blob) / max(len(data), 1),
    }


def novelty(pc: PointerCodec, data: bytes, baseline: bytes | None = None) -> dict:
    """Exact cost under the installed pack: the runtime out-of-depth signal.

    `payload_bpb` is the codec's own cost on `data`. With a `baseline`
    slice (in-domain calibration), `ratio` is cost over baseline: >1 is
    more novel than the calibration. The round-trip stays exact, so a
    novelty score never trades away the audit.
    """
    res = roundtrip(pc, data)
    if baseline:
        base = roundtrip(pc, baseline)
        res["baseline_bpb"] = base["payload_bpb"]
        res["ratio"] = res["payload_bpb"] / max(base["payload_bpb"], 1e-9)
    return res


def provenance(pc: PointerCodec, data: bytes, limit: int | None = None) -> dict:
    """Decode `data` and tag every span `copy@pack-offset` or `~neural`."""
    payload = pc.encode(data)
    got, spans = pc.decode(payload, len(data), trace=True)
    if got != data:
        raise ValueError("pointer: provenance mismatch")
    k = len(pc.lex.units)
    offs = pc.lex.offsets()
    tags = [(a, b, f"copy@{offs[s]}" if s < k else "~neural") for a, b, s in spans]
    if limit is not None:
        tags = tags[: max(0, limit)]
    span_bytes = sum(b - a for a, b, s in spans if s < k)
    return {
        "bytes": len(data),
        "frame": len(payload),
        "exact": True,
        "spans": len(spans),
        "copy_fraction": span_bytes / max(len(data), 1),
        "tags": tags,
    }


def verify(pc: PointerCodec, data: bytes) -> dict:
    """The north-star gate: exact codec, full attribution, zero mismatches."""
    payload = pc.encode(data)
    got, spans = pc.decode(payload, len(data), trace=True)
    k = len(pc.lex.units)
    blob = pc.lex.blob()
    mismatches = 0
    covered = 0
    for a, b, s in spans:
        if s >= k:
            continue
        covered += b - a
        off = pc.lex.offsets()[s]
        if blob[off : off + (b - a)] != data[a:b]:
            mismatches += 1
    contiguous = sum(b - a for a, b, _ in spans) == len(data)
    checks = {
        "exact": got == data,
        "attributed": contiguous,
        "resolved": mismatches == 0,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "spans": len(spans),
        "copy_fraction": covered / max(len(data), 1),
        "frame": len(payload),
        "mismatches": mismatches,
    }


def pack_ls(lex: codec.Lexicon) -> list[dict]:
    """The installed pack as rows: id, bytes, length."""
    return [
        {"id": i, "len": len(u), "unit": u.decode("utf-8", "replace")}
        for i, u in enumerate(lex.units)
    ]


def pack_retire(lex: codec.Lexicon, ids: list[int]) -> codec.Lexicon:
    """Retire units: ids and embeddings stay, the parse can never emit them."""
    for i in ids:
        if not 0 <= i < len(lex.units):
            raise ValueError(f"pack: unit {i} out of range")
    return codec.Lexicon(lex.units, sha=lex.sha, retired=lex.retired | set(ids))


def pack_diff(a: codec.Lexicon, b: codec.Lexicon) -> dict:
    """Units added, removed, retired, or restored between two packs."""
    added = [i for i, u in enumerate(b.units) if u not in a.units]
    removed = [i for i, u in enumerate(a.units) if u not in b.units]
    return {
        "added": added,
        "removed": removed,
        "retired": sorted(set(b.retired) - set(a.retired)),
        "unretired": sorted(set(a.retired) - set(b.retired)),
    }


_EXTEND_SUFFIXES = (
    b"1",
    b"x",
    b"a",
    b"pass",
    b"None",
    b"0",
    b"ValueError",
    b"1\n",
    b"x\n",
    b"pass\n",
    b"\n",
    b"\n\n",
    b":\n    pass",
    b":\n        pass",
    b":\n            pass",
    b":\n                pass",
    b"\n    pass",
    b"\n        pass",
    b"\n            pass",
    b"\n                pass",
    b" + 1",
    b" = 1",
    b" as x:\n    pass",
    b" in x:\n    pass",
)


def _parses(blob: bytes) -> bool:
    try:
        ast.parse(blob)
    except SyntaxError, ValueError, UnicodeDecodeError:
        return False
    return True


def _closers(blob: bytes) -> bytes:
    """The minimal suffix that closes open quotes and brackets.

    A small lexer: it skips strings and comments and stacks `([{`. The
    suffix is `quote`, then the closing brackets in reverse order.
    """
    stack: list[int] = []
    i, n = 0, len(blob)
    quote = b""
    while i < n:
        b = blob[i]
        if quote:
            if blob.startswith(quote, i):
                if len(quote) > 1 or not blob.startswith(quote * 2, i):
                    i += len(quote)
                    quote = b""
                    continue
            if b == 92 and len(quote) == 1:
                i += 2
                continue
            i += 1
            continue
        if b in (34, 39):
            triple = blob.startswith(blob[i : i + 1] * 3, i)
            quote = blob[i : i + (3 if triple else 1)]
            i += len(quote)
            continue
        if b == 35:
            j = blob.find(b"\n", i)
            i = n if j < 0 else j
            continue
        if b in (40, 91, 123):
            stack.append(b)
        elif b in (41, 93, 125) and stack:
            stack.pop()
        i += 1
    out = quote + (b"\n" if len(quote) == 3 else b"")
    closes = {40: b")", 91: b"]", 123: b"}"}
    return out + b"".join(closes[x] for x in reversed(stack))


_EXPR_SUFFIXES = (b"1", b"x", b"a", b"None", b"0", b"ValueError")


def _extendable(blob: bytes) -> bool:
    """True if `blob` parses or a witness completion parses.

    Sound: a `True` has an explicit witness `blob + suffix` that parses.
    Incomplete by construction: the suffix catalog is small, so some
    legal prefixes are refused. The final program is always re-parsed.
    `blob + expr + closer` covers an open bracket after an operator
    (`x = (1 +`), which neither order alone can finish.
    """
    if _parses(blob):
        return True
    closer = _closers(blob)
    if closer:
        if _parses(blob + closer):
            return True
        for expr in _EXPR_SUFFIXES:
            if _parses(blob + expr + closer):
                return True
    for suffix in _EXTEND_SUFFIXES:
        if _parses(blob + suffix):
            return True
        if closer and _parses(blob + closer + suffix):
            return True
    return False


def _tags(pc: PointerCodec, program: bytes) -> list[tuple[int, int, str]]:
    """Tag every byte copy@offset or ~neural; contiguous by construction."""
    offs = pc.lex.offsets()
    k = len(pc.lex.units)
    tags: list[tuple[int, int, str]] = []
    pos = 0
    for elem in elements(program, pc.lex):
        elem = int(elem)
        if elem < k:
            n = len(pc.lex.units[elem])
            tags.append((pos, pos + n, f"copy@{offs[elem]}"))
        else:
            n = 1
            tags.append((pos, pos + 1, "~neural"))
        pos += n
    return tags


def _close(
    pc: PointerCodec,
    cache: list[KV],
    h: torch.Tensor | None,
    pos: int,
    out: bytearray,
    closer: bytes,
    score: float,
) -> tuple[float, bytes] | None:
    """Price the minimal structural closer with the model; verify the program."""
    if not closer or pos + 16 >= pc.seq:
        return None
    cache2 = [KV(kv.k.clone(), kv.v.clone()) for kv in cache]
    hh, pp, sc = h, pos, score
    for elem in [int(x) for x in elements(closer, pc.lex)]:
        if hh is None:
            cdf = pc.first
        else:
            q, _ = pc._probs(hh)
            cdf = pc._cums(q[None])[0]
        p = np.diff(cdf).astype(np.float64)
        if elem < len(p):
            sc += float(np.log(max(p[elem], 1e-12)))
        hh = pc._feed(cache2, elem, pp)
        pp += 1
        if pp >= pc.seq:
            return None
    program = bytes(out) + closer
    return (sc, program) if _parses(program) else None


def _rank(score: float, n: int) -> float:
    """Length-normalised log-probability per emitted byte."""
    return score / max(n, 1)


def complete(
    pc: PointerCodec,
    prompt: bytes | None = None,
    nbytes: int = 256,
    temperature: float = 1.0,
    top_k: int = 8,
    max_steps: int = 48,
    min_emit: int = 32,
    width: int = 6,
    penalty: float = 0.5,
) -> dict:
    """Constrained decode: the best complete program, or a refusal.

    A beam of prefixes keeps the model's top-k units and bytes. At every
    node the model prices the minimal structural closer (quotes and
    brackets); the closer is emitted only if the whole program parses.
    Every returned program re-parses, so the result is sound. Programs
    are ranked by model log-probability per emitted byte, not by the raw
    sum: a raw sum always prefers the shortest docstring. A repeat
    penalty (`penalty` per recent unit) breaks the machine-gun loops of
    a small cortex. The best program is returned; a refusal is explicit.
    Every byte is tagged.
    """
    prompt = prompt or b""
    lines = prompt.split(b"\n")
    while lines and not _extendable(b"\n".join(lines)):
        lines = lines[:-1]
    prompt = b"\n".join(lines)
    cache = _cache(pc.model, pc.device)
    buf = [int(x) for x in elements(prompt, pc.lex)]
    pos = 0
    h = None
    for elem in buf:
        h = pc._feed(cache, elem, pos)
        pos += 1
        if pos == pc.seq:
            cache = _cache(pc.model, pc.device)
            pos, h = 0, None
    beams = [(0.0, cache, h, pos, bytearray(prompt), ())]
    best: tuple[float, bytes] | None = None
    steps = 0
    while beams and steps < max_steps:
        steps += 1
        nxt = []
        for score, cache, h, pos, out, recent in beams:
            done = _close(pc, cache, h, pos, out, _closers(bytes(out)), score)
            if done is not None and len(done[1]) - len(prompt) >= min_emit:
                rank = _rank(done[0], len(done[1]) - len(prompt))
                if best is None or rank > best[0]:
                    best = (rank, done[1])
            if pos >= pc.seq:
                continue
            if h is None:
                cdf = pc.first
            else:
                q, _ = pc._probs(h)
                cdf = pc._cums(q[None])[0]
            p = np.diff(cdf).astype(np.float64)
            if temperature != 1.0:
                p = np.power(p, 1.0 / temperature)
            total = p.sum()
            p = p / total if total > 0 else np.ones_like(p) / p.size
            for sym in np.argsort(-p)[: max(1, top_k)].tolist():
                if pc.k and sym < pc.k:
                    out2 = out + pc.lex.units[sym]
                    elem = sym
                else:
                    byte = (sym - pc.k) if pc.joint else sym
                    if not 0 <= byte < 256:
                        continue
                    out2 = bytearray(out)
                    out2.append(byte)
                    elem = pc.k + byte
                if len(out2) - len(prompt) > nbytes:
                    continue
                if not _extendable(bytes(out2)):
                    continue
                child = (
                    score
                    + float(np.log(max(p[sym], 1e-12)))
                    - penalty * recent.count(sym)
                )
                if _parses(bytes(out2)) and len(out2) - len(prompt) >= min_emit:
                    rank = _rank(child, len(out2) - len(prompt))
                    if best is None or rank > best[0]:
                        best = (rank, bytes(out2))
                    continue
                cache2 = [KV(kv.k.clone(), kv.v.clone()) for kv in cache]
                h2 = pc._feed(cache2, elem, pos)
                nxt.append((child, cache2, h2, pos + 1, out2, (recent + (sym,))[-64:]))
        if not nxt:
            break
        nxt.sort(key=lambda row: -_rank(row[0], len(row[4]) - len(prompt)))
        seen: set[bytes] = set()
        beams = []
        for row in nxt:
            key = bytes(row[4])
            if key in seen:
                continue
            seen.add(key)
            beams.append(row)
            if len(beams) >= width:
                break
    if best is not None:
        program = best[1]
        return {
            "ok": True,
            "program": program,
            "emitted": len(program) - len(prompt),
            "steps": steps,
            "tags": _tags(pc, program),
        }
    out = bytes(beams[0][4]) if beams else prompt
    return {
        "ok": False,
        "program": out,
        "emitted": len(out) - len(prompt),
        "steps": steps,
        "tags": _tags(pc, out),
    }
