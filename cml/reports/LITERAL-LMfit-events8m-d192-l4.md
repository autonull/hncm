# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-fit.bin`: 498 units; code `7ae9de7b4a15`, train 8,000,000 B, test 756,752 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 5000 steps
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.142 | 0.1408 | 0.9420 | 1.0828 | 0.9739 | 1,921,536 | 62 |

## Read

- total 1.0828 bpb vs trunk 0.9739: **-0.1089** (gate +0.03 regression: MISS).
- event ids cost 0.1408 bpb; literals cost 0.9420 at 649,612/756,752 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 62 s on one GPU (plus frozen-trunk eval).
