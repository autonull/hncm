# Event-only structural LM

- code corpus `7ae9de7b4a15`, train 8,000,000 B, held-out 756,752 B
- 1,024 templates, 1,024 fills in vocab; 24,944 train / 1,726 test event tokens
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 1000 steps
- bytes: frozen `-q2048` trunk; only event tokens are trained

| event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|
| 0.0103 | 0.9691 | 0.9793 | 0.9739 | 2,219,712 | 14 |

## Read

- total 0.9793 bpb vs trunk 0.9739: **-0.0054** (gate +0.03 regression: PASS).
- event bytes cost 0.0103; literals cost 0.9691 at 734,274/756,752 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback, so the 48 MB case is a training-data trade, not a GPU OOM.

Took 14 s on one GPU (plus frozen-trunk eval).
