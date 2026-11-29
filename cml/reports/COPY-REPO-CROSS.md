# Cross-project copy-or-generate LM

- trunk `codec-byte-model-code-756752-d448-l8-q2048`; 2048 B window; longest prior match: min 8 B, cap 64 B, depth 16; no head, no training
- pack = concatenated git histories; index = a sorted rolling hash of every min-length window, last depth sources per hash, each verified byte for byte

| holdout | mode | bytes | pack | coverage | precision | mean span | copy top1 | fallback top1 | trunk exact | combined | benefit | recovery |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `src/flask/app.py` | `cross` | 67,584 | 90,124,650 | 0.835 | 1.000 | 12.6 | 0.834 | 0.548 | 0.787 | **0.925** | +0.138 | 0.650 |
| `httpx/_models.py` | `cross` | 43,008 | 90,124,650 | 0.892 | 1.000 | 14.5 | 0.873 | 0.598 | 0.844 | **0.957** | +0.113 | 0.723 |
| `httpx/_client.py` | `cross` | 65,536 | 90,124,650 | 0.888 | 1.000 | 14.8 | 0.865 | 0.585 | 0.833 | **0.953** | +0.120 | 0.721 |

## Read

- the copy is verified byte for byte, so precision is 1.000 by construction; a hash miss only lowers coverage.
- the 2 MB generic pack covers 0.784 of held-out code; the repo memory is the stronger source at the same exactness.
- `version` keeps the held-out file's earlier versions in the pack; `cross` removes its whole history.
- this is a capability metric: copy coverage and exact next-byte recall, not code length.
