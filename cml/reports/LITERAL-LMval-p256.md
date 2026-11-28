# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-256.bin`: 256 units; code `7ae9de7b4a15`, train 28,332,483 B, test 4,423,845 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.422 | 0.1121 | 0.6460 | 0.7581 | 0.7833 | 1,924,224 | 158 |

- payload 0.7581 bpb (event + literal); pack table `2,895` B = 0.0052 bpb once
- exact lines 1,867/111,443 = 0.017; round-trip OK

## Read

- charged total 0.7633 bpb vs trunk 0.7833: **+0.0200** (gate +0.03 regression: PASS).
- event ids cost 0.1121 bpb; literals cost 0.6460 at 2,556,353/4,423,845 bytes; table 0.0052 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 158 s on one GPU (plus frozen-trunk eval).
