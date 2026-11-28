# Pack events: trained structure on a shipped pack

- pack `runs/a02-256/artifacts/pack.bin`: 256 units; code `7ae9de7b4a15`, train 200,000 B, test 100,000 B
- event model d64 x 1 layers x 4 heads, seq 64, batch 4, 10 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.400 | 0.9289 | 0.9105 | 1.8394 | 1.1090 | 86,720 | 1 |

- payload 1.8394 bpb (event + literal); pack table `2,895` B = 0.2316 bpb once
- exact lines 133/2,164 = 0.061; round-trip OK
- decode digest `be32faf43966a1fe`; pack sha `2839dd8b77e78f71`
- model `/home/me/hncm/cml/runs/struct-arch-smoke/model.pt`; config bound to the pack

## Read

- charged total 2.0710 bpb vs trunk 1.1090: **-0.9620** (gate +0.03 regression: MISS).
- event ids cost 0.9289 bpb; literals cost 0.9105 at 60,023/100,000 bytes; table 0.2316 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 1 s on one GPU (plus frozen-trunk eval).
