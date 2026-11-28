# Pack events: trained structure on a shipped pack

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 units; code `7ae9de7b4a15`, train 28,332,483 B, test 4,423,845 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.668 | 0.3824 | 0.4548 | 0.8372 | 0.7833 | 2,071,680 | 183 |

- payload 0.8372 bpb (event + literal); pack table `11,333` B = 0.0205 bpb once
- exact lines 7,853/111,443 = 0.070; round-trip OK

## Read

- charged total 0.8577 bpb vs trunk 0.7833: **-0.0744** (gate +0.03 regression: MISS).
- event ids cost 0.3824 bpb; literals cost 0.4548 at 1,467,549/4,423,845 bytes; table 0.0205 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 183 s on one GPU (plus frozen-trunk eval).
