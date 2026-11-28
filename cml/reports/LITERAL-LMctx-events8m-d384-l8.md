# Pack events: trained structure on a shipped pack

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 units; code `7ae9de7b4a15`, train 8,000,000 B, test 756,752 B
- event model d384 x 8 layers x 8 heads, seq 256, batch 32, 5000 steps; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.686 | 0.6505 | 0.5227 | 1.1733 | 0.9739 | 14,774,016 | 161 |

## Read

- total 1.1733 bpb vs trunk 0.9739: **-0.1994** (gate +0.03 regression: MISS).
- event ids cost 0.6505 bpb; literals cost 0.5227 at 237,376/756,752 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 161 s on one GPU (plus frozen-trunk eval).
