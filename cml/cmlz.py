"""Self-contained arithmetic bitstreams for the structural LMs.

Two modes share one container:

- ``struct``: the generative pack-token LM predicts every token on the flat
  span + byte vocabulary, so the stream is self-delimiting once the token
  count is in the header.
- ``events``: the compression event LM predicts spans, the frozen byte trunk
  codes literal bytes, and an adaptive gap model carries the parse
  segmentation (literal run lengths).  The parse is transmitted, not
  re-derived, so decode never reruns the greedy parse.

The header carries the pack identity (and optionally its bytes), the model
identity (and optionally its state), and the input digest.  Decode verifies
the digest before writing the output.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import cml
import codec
import structlm

MAGIC = b"CMLZ"
VERSION = 1
BYTE = 256


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return cml.ROOT / p


def _read_artifact(path: str | Path | None, blob: str | None, sha: str) -> dict:
    if blob is not None:
        raw = _unb64(blob)
    else:
        raw = _resolve(path or "").read_bytes()
    if sha and _sha(raw) != sha:
        raise ValueError("cmlz: model digest does not match the header")
    return torch.load(io.BytesIO(raw), map_location=_device(), weights_only=False)


def _units_from(cfg: dict) -> tuple[bytes, ...]:
    return tuple(entry.data for entry in cml.read_pack(_resolve(cfg["pack"])))


# --- arithmetic helpers ---------------------------------------------------


def _cums(logits: torch.Tensor) -> np.ndarray:
    probs = torch.softmax(logits.detach().float(), -1).cpu().numpy()
    counts = codec.quant(probs)
    return np.concatenate(([0], np.cumsum(counts)))


def _put(enc: codec.ArithEncoder, cums: np.ndarray, sym: int) -> None:
    enc.encode(int(cums[sym]), int(cums[sym + 1]), int(cums[-1]))


def _get(dec: codec.ArithDecoder, cums: np.ndarray) -> int:
    total = int(cums[-1])
    target = dec.target(total)
    sym = int(np.searchsorted(cums, target, side="right")) - 1
    dec.update(int(cums[sym]), int(cums[sym + 1]), total)
    return sym


# --- model reconstruction -------------------------------------------------


def _build_struct(cfg: dict, state: dict, units: tuple[bytes, ...]) -> torch.nn.Module:
    nspans = len(units)
    vocab = BYTE if cfg.get("byte_only") else nspans + BYTE
    d, layers, heads, seq = (cfg[k] for k in ("d", "layers", "heads", "seq"))
    p = float(cfg.get("dropout") or 0.0)
    if cfg.get("factor"):
        model = structlm.FactorLM(vocab, nspans, d, layers, heads, seq)
    elif cfg.get("rope"):
        model = structlm.RopeTrunk(vocab, d, layers, heads, seq, p)
    elif cfg.get("modern"):
        model = structlm.ModernTrunk(vocab, d, layers, heads, seq)
    elif p > 0:
        model = structlm.DropTrunk(vocab, d, layers, heads, seq, p)
    else:
        model = cml.Trunk(vocab, d, layers, heads, seq)
    model.load_state_dict(state)
    return model.to(_device()).eval()


def _build_events(cfg: dict, state: dict) -> torch.nn.Module:
    model = cml.Trunk(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["seq"])
    model.load_state_dict(state)
    return model.to(_device()).eval()


def _build_byte(raw: bytes) -> torch.nn.Module:
    data = torch.load(io.BytesIO(raw), map_location=_device(), weights_only=False)
    cfg = data["cfg"]
    model = cml.Trunk(BYTE, cfg.d, cfg.layers, cfg.heads, cfg.seq)
    model.load_state_dict(data["state"])
    return model.to(_device()).eval()


# --- struct mode ----------------------------------------------------------


def _encode_struct(
    model: torch.nn.Module,
    units: tuple[bytes, ...],
    data: bytes,
    cfg: dict,
) -> tuple[bytes, int]:
    byte_only = bool(cfg.get("byte_only"))
    factor = bool(cfg.get("factor"))
    nspans = len(units)
    vocab = BYTE if byte_only else nspans + BYTE
    seq = int(cfg["seq"])
    ids = (
        structlm.byte_stream(data) if byte_only else structlm.encode(data, units)
    ).tolist()
    n = len(ids)
    enc = codec.ArithEncoder()
    if n == 0:
        return enc.finish(), 0
    first = int(ids[0])
    enc.encode(first, first + 1, vocab)
    # One forward per target with the exact prefix the decoder sees.  A batched
    # window forward is not bit-exact against the decoder's growing prefix.
    with torch.no_grad():
        for i in range(1, n):
            start = ((i - 1) // seq) * seq
            inp = torch.tensor([ids[start:i]], device=_device())
            if factor:
                h = model.body.hidden(inp)[0, -1]
                token = int(ids[i])
                is_byte = token >= nspans
                _put(enc, _cums(model.kind(h)), 1 if is_byte else 0)
                head = model.byte_head(h) if is_byte else model.span_head(h)
                sym = token - nspans if is_byte else token
                _put(enc, _cums(head), sym)
            else:
                _put(enc, _cums(model(inp)[0, -1]), int(ids[i]))
    return enc.finish(), n


def _decode_struct(
    model: torch.nn.Module,
    units: tuple[bytes, ...],
    header: dict,
    payload: bytes,
) -> bytes:
    n = int(header["n_tokens"])
    if n == 0:
        return b""
    byte_only = bool(header["byte_only"])
    factor = bool(header["factor"])
    nspans = len(units)
    vocab = int(header["vocab"])
    seq = int(header["seq"])
    dec = codec.ArithDecoder(payload)
    first = dec.target(vocab)
    dec.update(first, first + 1, vocab)
    ids = [first]
    for i in range(1, n):
        start = ((i - 1) // seq) * seq
        inp = torch.tensor([ids[start:i]], device=_device())
        with torch.no_grad():
            if factor:
                h = model.body.hidden(inp)[0, -1]
                kind = _get(dec, _cums(model.kind(h)))
                if kind:
                    token = nspans + _get(dec, _cums(model.byte_head(h)))
                else:
                    token = _get(dec, _cums(model.span_head(h)))
            else:
                token = _get(dec, _cums(model(inp)[0, -1]))
        ids.append(token)
    return bytes(ids) if byte_only else structlm.decode(ids, units)


# --- events mode ----------------------------------------------------------


class GapCoder:
    """Adaptive run-length model: one symbol per span, escape for long runs."""

    def __init__(self) -> None:
        self.row = codec.Counts(BYTE, init=np.ones(BYTE, dtype=np.int64))

    def encode(self, enc: codec.ArithEncoder, gap: int) -> None:
        sym = min(gap, BYTE - 1)
        _put(enc, self.row.cums(), sym)
        self.row.update(sym)
        if sym == BYTE - 1:
            enc.encode(gap, gap + 1, 1 << 32)

    def decode(self, dec: codec.ArithDecoder) -> int:
        sym = _get(dec, self.row.cums())
        self.row.update(sym)
        if sym == BYTE - 1:
            gap = dec.target(1 << 32)
            dec.update(gap, gap + 1, 1 << 32)
            return gap
        return sym


class LiteralCoder:
    """The frozen byte trunk, fed every byte, coding only literal bytes."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.seq = model.pos.num_embeddings
        self.cache = self._cache()
        self.h: torch.Tensor | None = None
        self.n = 0

    def _cache(self) -> list[cml.KV]:
        heads = self.model.blocks[0].heads
        d = self.model.tok.embedding_dim
        shape = (1, heads, 0, d // heads)
        return [
            cml.KV(
                torch.empty(shape, device=_device()),
                torch.empty(shape, device=_device()),
            )
            for _ in self.model.blocks
        ]

    def _reset(self) -> None:
        self.cache = self._cache()
        self.h = None

    @torch.no_grad()
    def _probs(self) -> np.ndarray:
        logits = F.linear(self.h, self.model.tok.weight).reshape(-1)
        return _cums(logits)

    @torch.no_grad()
    def _advance(self, sym: int) -> None:
        pos = self.n % self.seq
        x = self.model.tok(torch.tensor([[sym]], device=_device()))
        h = x + self.model.pos.weight[pos]
        for block, kv in zip(self.model.blocks, self.cache):
            h = cml.block_step(block, h, kv)
        self.h = self.model.ln(h)
        self.n += 1

    def context(self, sym: int) -> None:
        if self.n % self.seq == 0:
            self._reset()
        self._advance(sym)

    def code(self, sym: int | None, enc=None, dec=None) -> int:
        if self.n % self.seq == 0:
            self._reset()
        if self.h is not None:
            cums = self._probs()
            if enc is not None:
                _put(enc, cums, int(sym))
            else:
                sym = _get(dec, cums)
        elif enc is not None:
            enc.encode(int(sym), int(sym) + 1, BYTE)
        else:
            sym = dec.target(BYTE)
            dec.update(sym, sym + 1, BYTE)
        self._advance(int(sym))
        return int(sym)


class EventCoder:
    """The event LM, reset at the same ``seq`` boundaries as training."""

    def __init__(self, model: torch.nn.Module, nspans: int, seq: int) -> None:
        self.model = model
        self.nspans = nspans
        self.seq = seq
        self.ctx: list[int] = []

    def add(self, sym: int) -> None:
        self.ctx.append(sym)

    def _cums(self) -> np.ndarray | None:
        i = len(self.ctx)
        if i == 0:
            return None
        start = ((i - 1) // self.seq) * self.seq
        prefix = self.ctx[start:i]
        x = torch.tensor([prefix], device=_device())
        with torch.no_grad():
            logits = self.model(x)[0, -1]
        return _cums(logits)

    def code(self, sym: int | None, enc=None, dec=None) -> int:
        cums = self._cums()
        if cums is None:
            if enc is not None:
                enc.encode(int(sym), int(sym) + 1, self.nspans)
            else:
                sym = dec.target(self.nspans)
                dec.update(sym, sym + 1, self.nspans)
        elif enc is not None:
            _put(enc, cums, int(sym))
        else:
            sym = _get(dec, cums)
        self.ctx.append(int(sym))
        return int(sym)


def _tokens(data: bytes, units: tuple[bytes, ...]) -> list[tuple[str, int]]:
    lex = codec.Lexicon(units)
    parse, _ = codec.greedy_parse(data, lex, 16)
    out: list[tuple[str, int]] = []
    pos = 0
    for sym in parse:
        if sym < 0:
            out.append(("lit", data[pos]))
            pos += 1
        else:
            out.append(("span", sym))
            pos += len(units[sym])
    return out


def parse_bounds(data: bytes, units: tuple[bytes, ...]) -> dict:
    """The ideal gap code length for no context and for (prev gap, prev span).

    The event and literal channels are separate; this bounds only the parse
    segmentation that a self-contained stream must also carry.
    """
    tokens = _tokens(data, units)
    gaps: list[tuple[int, int]] = []
    gap = 0
    for kind, value in tokens:
        if kind == "lit":
            gap += 1
        else:
            gaps.append((gap, value))
            gap = 0
    n = max(len(data), 1)
    count = max(len(gaps), 1)

    def total(key) -> float:
        rows: dict[object, list[int]] = {}
        for i, (g, span) in enumerate(gaps):
            rows.setdefault(key(i, g, span), []).append(g)
        bits = 0.0
        for values in rows.values():
            counts: dict[int, int] = {}
            for value in values:
                counts[value] = counts.get(value, 0) + 1
            m = len(values)
            bits -= sum(c * math.log2(c / m) for c in counts.values())
        return bits

    order0 = total(lambda i, g, s: 0)
    order1 = total(lambda i, g, s: (gaps[i - 1][0], gaps[i - 1][1]) if i else (-1, -1))
    return {
        "n": len(data),
        "spans": len(gaps),
        "order0_bits_per_span": order0 / count,
        "order1_bits_per_span": order1 / count,
        "order0_bpb": order0 / n,
        "order1_bpb": order1 / n,
    }


def parse_bounds_file(model_path: Path, data: bytes) -> dict:
    artifact = torch.load(
        _resolve(model_path), map_location=_device(), weights_only=False
    )
    cfg = artifact["cfg"]
    units = _units_from(cfg)
    return parse_bounds(data, units)


def _encode_events(
    model: torch.nn.Module,
    units: tuple[bytes, ...],
    byte_model: torch.nn.Module,
    data: bytes,
    seq: int,
) -> tuple[bytes, int, int]:
    tokens = _tokens(data, units)
    nspans = len(units)
    enc = codec.ArithEncoder()
    gaps = GapCoder()
    events = EventCoder(model, nspans, seq)
    literals = LiteralCoder(byte_model)
    i = 0
    gap = 0
    spans = 0
    while i < len(tokens):
        kind, value = tokens[i]
        if kind == "lit":
            gap += 1
            i += 1
            continue
        gaps.encode(enc, gap)
        for j in range(i - gap, i):
            byte = tokens[j][1]
            literals.code(byte, enc=enc)
            events.add(nspans + byte)
        events.code(value, enc=enc)
        for byte in units[value]:
            literals.context(byte)
        spans += 1
        gap = 0
        i += 1
    # Trailing literals are implied by the original length; encode only the
    # literal bytes themselves.
    for j in range(len(tokens) - gap, len(tokens)):
        byte = tokens[j][1]
        literals.code(byte, enc=enc)
        events.add(nspans + byte)
    total_literals = sum(1 for kind, _ in tokens if kind == "lit")
    return enc.finish(), spans, total_literals


def _decode_events(
    model: torch.nn.Module,
    units: tuple[bytes, ...],
    byte_model: torch.nn.Module,
    header: dict,
    payload: bytes,
) -> bytes:
    n = int(header["n"])
    nspans = len(units)
    seq = int(header["seq"])
    dec = codec.ArithDecoder(payload)
    gaps = GapCoder()
    events = EventCoder(model, nspans, seq)
    literals = LiteralCoder(byte_model)
    out = bytearray()
    for _ in range(int(header["n_spans"])):
        gap = gaps.decode(dec)
        for _ in range(gap):
            byte = literals.code(None, dec=dec)
            out.append(byte)
            events.add(nspans + byte)
        sym = events.code(None, dec=dec)
        out += units[sym]
        for byte in units[sym]:
            literals.context(byte)
    while len(out) < n:
        byte = literals.code(None, dec=dec)
        out.append(byte)
        events.add(nspans + byte)
    if len(out) != n:
        raise ValueError("cmlz: decoded length does not match the header")
    return bytes(out)


# --- container ------------------------------------------------------------


def frame(header: dict, payload: bytes) -> bytes:
    blob = json.dumps(header, sort_keys=True).encode("utf-8")
    return MAGIC + bytes([VERSION]) + struct.pack("<I", len(blob)) + blob + payload


def unframe(blob: bytes) -> tuple[dict, bytes]:
    if blob[:4] != MAGIC:
        raise ValueError("cmlz: bad magic")
    version = blob[4]
    if version != VERSION:
        raise ValueError(f"cmlz: unsupported version {version}")
    size = struct.unpack_from("<I", blob, 5)[0]
    header = json.loads(blob[9 : 9 + size])
    return header, blob[9 + size :]


def encode(
    model_path: Path,
    data: bytes,
    *,
    embed_model: bool = False,
    embed_pack: bool = False,
    byte_model_path: Path | None = None,
) -> tuple[bytes, dict]:
    model_file = _resolve(model_path)
    raw = model_file.read_bytes()
    artifact = torch.load(io.BytesIO(raw), map_location=_device(), weights_only=False)
    cfg = artifact["cfg"]
    units = _units_from(cfg)
    lex = codec.Lexicon(units)
    pack_file = _resolve(cfg["pack"])
    header: dict = {
        "version": VERSION,
        "n": len(data),
        "digest": _sha(data),
        "model": str(model_file),
        "model_sha": _sha(raw),
        "pack": str(pack_file),
        "pack_sha": _sha(pack_file.read_bytes()),
        "lex_sha": lex.sha,
        "seq": int(cfg["seq"]),
        "n_units": len(units),
    }
    if embed_model:
        header["model_b64"] = _b64(raw)
    if embed_pack:
        header["pack_b64"] = _b64(lex.blob())
    if "event_context" in cfg:
        if not cfg.get("event_context"):
            raise ValueError("cmlz: events mode needs event_context")
        byte_path = _resolve(
            byte_model_path
            or cml.RUNS / "codec-byte-model-code-756752-d448-l8-q2048" / "model.pt"
        )
        byte_raw = byte_path.read_bytes()
        byte_model = _build_byte(byte_raw)
        model = _build_events(cfg, artifact["state"])
        payload, spans, literals = _encode_events(
            model, units, byte_model, data, int(cfg["seq"])
        )
        header.update(
            {
                "mode": "events",
                "byte_model": str(byte_path),
                "byte_model_sha": _sha(byte_raw),
                "n_spans": spans,
                "n_literals": literals,
                "n_tokens": None,
                "factor": False,
                "byte_only": False,
            }
        )
        if embed_model:
            header["byte_model_b64"] = _b64(byte_raw)
    else:
        model = _build_struct(cfg, artifact["state"], units)
        payload, tokens = _encode_struct(model, units, data, cfg)
        header.update(
            {
                "mode": "struct",
                "n_tokens": tokens,
                "vocab": BYTE if cfg.get("byte_only") else len(units) + BYTE,
                "factor": bool(cfg.get("factor")),
                "byte_only": bool(cfg.get("byte_only")),
                "n_spans": None,
                "n_literals": None,
            }
        )
    stream = frame(header, payload)
    return stream, header


def decode(blob: bytes) -> tuple[bytes, dict]:
    header, payload = unframe(blob)
    cfg = None
    artifact = _read_artifact(
        header.get("model"), header.get("model_b64"), header["model_sha"]
    )
    cfg = artifact["cfg"]
    if header.get("pack_b64"):
        lex = codec.Lexicon.from_blob(_unb64(header["pack_b64"]))
        units = lex.units
    else:
        units = tuple(entry.data for entry in cml.read_pack(_resolve(header["pack"])))
        if codec.Lexicon(units).sha != header["lex_sha"]:
            raise ValueError("cmlz: pack digest does not match the header")
    if header["mode"] == "struct":
        model = _build_struct(cfg, artifact["state"], units)
        data = _decode_struct(model, units, header, payload)
    else:
        model = _build_events(cfg, artifact["state"])
        byte_raw = (
            _unb64(header["byte_model_b64"])
            if header.get("byte_model_b64")
            else _resolve(header["byte_model"]).read_bytes()
        )
        if _sha(byte_raw) != header["byte_model_sha"]:
            raise ValueError("cmlz: byte model digest does not match the header")
        byte_model = _build_byte(byte_raw)
        data = _decode_events(model, units, byte_model, header, payload)
    if len(data) != int(header["n"]):
        raise ValueError("cmlz: decoded length does not match the header")
    if _sha(data) != header["digest"]:
        raise ValueError("cmlz: decoded digest does not match the header")
    return data, header


def encode_file(
    model: Path,
    src: Path,
    dst: Path,
    *,
    embed_model: bool = False,
    embed_pack: bool = False,
    byte_model: Path | None = None,
) -> dict:
    data = src.read_bytes()
    stream, header = encode(
        model,
        data,
        embed_model=embed_model,
        embed_pack=embed_pack,
        byte_model_path=byte_model,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(stream)
    n = max(len(data), 1)
    payload = stream[9 + struct.unpack_from("<I", stream, 5)[0] :]
    header_bytes = len(stream) - len(payload)
    return {
        "mode": header["mode"],
        "n": len(data),
        "header_bytes": header_bytes,
        "payload_bytes": len(payload),
        "stream_bytes": len(stream),
        "payload_bpb": 8 * len(payload) / n,
        "stream_bpb": 8 * len(stream) / n,
        "digest": header["digest"],
        "n_tokens": header.get("n_tokens"),
        "n_spans": header.get("n_spans"),
        "n_literals": header.get("n_literals"),
    }


def decode_file(src: Path, dst: Path) -> dict:
    blob = src.read_bytes()
    data, header = decode(blob)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    n = max(len(data), 1)
    payload = blob[9 + struct.unpack_from("<I", blob, 5)[0] :]
    return {
        "mode": header["mode"],
        "n": len(data),
        "header_bytes": len(blob) - len(payload),
        "payload_bytes": len(payload),
        "stream_bytes": len(blob),
        "payload_bpb": 8 * len(payload) / n,
        "stream_bpb": 8 * len(blob) / n,
        "digest": header["digest"],
    }
