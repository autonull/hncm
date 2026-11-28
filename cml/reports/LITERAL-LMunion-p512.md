# Pack events: trained structure on a shipped pack

- pack `runs/a02-256/artifacts/pack.bin`: 256 units; code `7ae9de7b4a15`, train 32,000,000 B, test 710,801 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.407 | 0.1415 | 0.8352 | 0.9767 | 1.0397 | 1,924,224 | 127 |

- payload 0.9767 bpb (event + literal); pack table `2,895` B = 0.0326 bpb once
- exact lines 542/15,962 = 0.034; round-trip OK

## Read

- charged total 1.0093 bpb vs trunk 1.0397: **+0.0304** (gate +0.03 regression: PASS).
- event ids cost 0.1415 bpb; literals cost 0.8352 at 421,538/710,801 bytes; table 0.0326 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 127 s on one GPU (plus frozen-trunk eval).
