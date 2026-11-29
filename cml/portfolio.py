"""CMLP: the installed structural codec, or gzip when the codec loses.

The struct arm is exact and wins on code.  Gzip is the general fallback.
`encode` prices both and stores the smaller; `decode` reads the arm and
delegates.  The container adds ten bytes, so it never loses to gzip by
more than the arm byte and the length.
"""

from __future__ import annotations

import struct
import time
import zlib
from pathlib import Path

import cmlz

MAGIC = b"CMLP"
VERSION = 1
HEADER = 10


def encode(model: Path, data: bytes) -> tuple[bytes, dict]:
    t0 = time.perf_counter()
    stream, _ = cmlz.encode(model, data)
    gzip = zlib.compress(data, 9)
    arm, payload = (0, stream) if len(stream) <= len(gzip) else (1, gzip)
    blob = MAGIC + struct.pack("<BBI", VERSION, arm, len(data)) + payload
    n = max(len(data), 1)
    return blob, {
        "arm": "struct" if arm == 0 else "gzip",
        "n": len(data),
        "struct_bytes": len(stream),
        "gzip_bytes": len(gzip),
        "payload_bytes": len(payload),
        "stream_bytes": len(blob),
        "stream_bpb": 8 * len(blob) / n,
        "seconds": time.perf_counter() - t0,
    }


def decode(blob: bytes) -> tuple[bytes, str]:
    if blob[:4] != MAGIC:
        raise ValueError("portfolio: bad magic")
    version, arm, n = struct.unpack_from("<BBI", blob, 4)
    if version != VERSION:
        raise ValueError(f"portfolio: unsupported version {version}")
    payload = blob[HEADER:]
    if arm == 0:
        data, _ = cmlz.decode(payload)
        mode = "struct"
    elif arm == 1:
        data = zlib.decompress(payload)
        mode = "gzip"
    else:
        raise ValueError(f"portfolio: unknown arm {arm}")
    if len(data) != n:
        raise ValueError("portfolio: decoded length does not match the header")
    return data, mode


def encode_file(model: Path, src: Path, dst: Path) -> dict:
    data = src.read_bytes()
    blob, metrics = encode(model, data)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob)
    return metrics


def decode_file(src: Path, dst: Path) -> dict:
    data, mode = decode(src.read_bytes())
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    return {"mode": mode, "n": len(data)}
