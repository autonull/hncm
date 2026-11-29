# CMLP: the per-file portfolio codec

`cml cmlp encode` prices the installed struct codec and gzip on the same
bytes, stores the smaller, and records the arm.  `decode` reads the arm and
delegates.  The container adds **10 bytes**.

```
magic CMLP (4) | version (1) | arm (1) | n (4) | payload
```

| arm | payload | exact |
|---|---|---|
| 0 | `cmlz` struct stream, installed model + pack | digest |
| 1 | zlib level 9 | zlib |

## Measured

| slice | struct B | gzip B | arm | stream bpb |
|---|---:|---:|---|---:|
| 4 KiB code | 1,099 | 1,508 | **struct** | **2.166** |
| 16 KiB code | 3,275 | 4,582 | **struct** | **1.605** |
| 4 KiB shakespeare | 2,392 | 1,957 | **gzip** | 3.842 |

- On code, the installed struct stream beats gzip at 4 KiB and 16 KiB.
  At 4 KiB it saves 399 B = 0.78 bpb; the 10-byte header is included.
- On prose, gzip wins and the portfolio is gzip + 10 B.  It never loses to
  gzip by more than the header.
- The struct arm is exact; the digest is in the `cmlz` header.  The gzip
  arm is exact by zlib.

### Struct speed-size (4 KiB code)

| pack | model params | stream B | bpb | seconds |
|---|---:|---:|---:|---:|
| 256 | 4.9M | 1,187 | 2.318 | **8.0** |
| **1,024** | 32.2M | **1,099** | **2.146** | 13.0 |

The 1,024 arm is 8% smaller, 1.6x slower, and 6.6x larger in model
memory.  The 1,024 is the default; the 256 is the fast arm when latency
or GPU memory matters more than 8% bytes.

## Read

- The product is an **installed code codec with a general fallback**, not a
  universal structural codec.  The 0.974/1.05 code numbers are code-only.
- The selector is the actual size, not a domain heuristic, so it cannot
  pick the wrong arm.
- The encode cost is the sum of both arms: 13-16 s for 4 KiB, ~50 s for
  16 KiB.  This is a storage codec, not an interactive one.
- The struct arm needs the model and pack installed.  `--embed` in `cmlz`
  makes a portable artifact but its 123 MB model dominates small files.
