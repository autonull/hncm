# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-128.bin`: 128 units; code `7ae9de7b4a15`, train 32,000,000 B, test 756,752 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.231 | 0.0397 | 0.9119 | 0.9516 | 0.9739 | 1,899,648 | 135 |

- pack table `1,506` B = 0.0159 bpb once (charged total 0.9675); P1b, not in the gate
- exact lines 571/17,822 = 0.032; round-trip OK

## Read

- total 0.9516 bpb vs trunk 0.9739: **+0.0223** (gate +0.03 regression: PASS).
- event ids cost 0.0397 bpb; literals cost 0.9119 at 582,082/756,752 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 135 s on one GPU (plus frozen-trunk eval).
