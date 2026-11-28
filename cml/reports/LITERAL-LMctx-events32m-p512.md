# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-512.bin`: 512 units; code `7ae9de7b4a15`, train 32,000,000 B, test 756,752 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.586 | 0.2928 | 0.6420 | 0.9348 | 0.9739 | 1,973,376 | 123 |

- pack table `5,530` B = 0.0585 bpb once (charged total 0.9932); P1b, not in the gate
- exact lines 1,469/17,822 = 0.082; round-trip OK

## Read

- total 0.9348 bpb vs trunk 0.9739: **+0.0391** (gate +0.03 regression: PASS).
- event ids cost 0.2928 bpb; literals cost 0.6420 at 313,541/756,752 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 123 s on one GPU (plus frozen-trunk eval).
