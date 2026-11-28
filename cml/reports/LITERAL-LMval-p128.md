# Pack events: trained structure on a shipped pack

- pack `/tmp/pack-128.bin`: 128 units; code `7ae9de7b4a15`, train 28,332,483 B, test 4,423,845 B
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 10000 steps, seed 0; literal bytes are context
- bytes: frozen `-q2048` trunk; only pack event ids are trained

| coverage | event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0.269 | 0.0428 | 0.7329 | 0.7758 | 0.7833 | 1,899,648 | 159 |

- payload 0.7758 bpb (event + literal); pack table `1,506` B = 0.0027 bpb once
- exact lines 1,155/111,443 = 0.010; round-trip OK

## Read

- charged total 0.7785 bpb vs trunk 0.7833: **+0.0048** (gate +0.03 regression: PASS).
- event ids cost 0.0428 bpb; literals cost 0.7329 at 3,235,508/4,423,845 bytes; table 0.0027 bpb.
- this trains only the event model; the frozen trunk supplies byte fallback and the pack supplies structure, so no 48 MB vocab build.

Took 159 s on one GPU (plus frozen-trunk eval).
