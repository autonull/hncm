# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-512.bin`: 512 units; code `7ae9de7b4a15`, train 28,332,483 B, test 4,423,845 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.565 | 0.2401 | 0.5453 | 0.7854 | 0.7833 | 1,973,376 | 229 |

- payload 0.7854 bpb (event + literal); pack table `5,530` B = 0.0100 bpb once
- exact lines 6,383/111,443 = 0.057; round-trip OK

## Read

- charged total 0.7954 bpb vs trunk 0.7833: **-0.0121** (gate +0.03 regression: PASS).
- event ids cost 0.2401 bpb; literals cost 0.5453 at 1,923,097/4,423,845 bytes; table 0.0100 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 229 s on one GPU (plus frozen-trunk eval).
