# Pack events: trained structure on a shipped pack

- pack `runs/a02-256/artifacts/pack.bin`: 256 units; code `7ae9de7b4a15`, train 32,000,000 B, test 756,752 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.410 | 0.1290 | 0.7850 | 0.9140 | 0.9739 | 1,924,224 | 155 |

- payload 0.9140 bpb (event + literal); pack table `2,895` B = 0.0306 bpb once
- exact lines 996/17,822 = 0.056; round-trip OK
- decode digest `05dc8225931ea33b`; pack sha `2839dd8b77e78f71`
- model `/home/me/hncm/cml/runs/struct-arch-p256/model.pt`; config bound to the pack

## Read

- charged total 0.9446 bpb vs trunk 0.9739: **+0.0293** (gate +0.03 regression: PASS).
- event ids cost 0.1290 bpb; literals cost 0.7850 at 446,488/756,752 bytes; table 0.0306 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 155 s on one GPU (plus frozen-trunk eval).
