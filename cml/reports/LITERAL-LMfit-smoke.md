# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-fit.bin`: 498 units; code `7ae9de7b4a15`, train 200,000 B, test 100,000 B
- event model d64 x 1 layers x 4 heads, seq 64, batch 4, 10 steps
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.147 | 0.1019 | 1.0758 | 1.1777 | 1.1090 | 85,824 | 0 |

## Read

- total 1.1777 bpb vs trunk 1.1090: **-0.0687** (gate +0.03 regression: MISS).
- event ids cost 0.1019 bpb; literals cost 1.0758 at 85,344/100,000 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 0 s on one GPU (plus frozen-trunk eval).
