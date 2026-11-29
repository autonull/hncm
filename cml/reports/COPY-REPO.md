# Repo-grounded copy-or-generate LM

- trunk `codec-byte-model-code-756752-d448-l8-q2048`; 2048 B window; longest prior match: min 8 B, cap 64 B, depth 16; no head, no training
- pack = concatenated git histories; index = a sorted rolling hash of every min-length window, last depth sources per hash, each verified byte for byte
- memory pack 89,846,691 B from 1,822 versions
- held-out `fastapi/routing.py` at HEAD, 277,959 B; mode `version`
- memory pack 71,008,255 B from 1,629 versions
- held-out `fastapi/routing.py` at HEAD, 277,959 B; mode `cross`

| holdout | pack | coverage | precision | mean span | copy top1 | fallback top1 | trunk exact | combined | benefit | recovery |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `version` | 89,846,691 | 0.993 | 1.000 | 34.6 | 0.821 | 0.605 | 0.819 | **0.997** | +0.178 | 0.985 |
| `cross` | 71,008,255 | 0.871 | 1.000 | 15.3 | 0.859 | 0.552 | 0.819 | **0.942** | +0.123 | 0.681 |

## Read

- the copy is verified byte for byte, so precision is 1.000 by construction; a hash miss only lowers coverage.
- the 2 MB generic pack covers 0.784 of held-out code; the repo memory is the stronger source at the same exactness.
- this is a capability metric: copy coverage and exact next-byte recall, not code length.
