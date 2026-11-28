# Event-only structural LM

- code corpus `7ae9de7b4a15`, train 8,000,000 B, held-out 756,752 B
- 1,398 templates, 10,964 fills in vocab; 27,407 train / 1,829 test event tokens
- event model d192 x 4 layers x 4 heads, seq 256, batch 32, 1000 steps
- bytes: frozen `-q2048` trunk; only event tokens are trained

| event bpb | literal bpb | total bpb | trunk bpb | params | seconds |
|---:|---:|---:|---:|---:|---:|
| 0.0143 | 0.9681 | 0.9824 | 0.9739 | 4,200,000 | 16 |

## Read

- total 0.9824 bpb vs trunk 0.9739: **-0.0085** (gate +0.03 regression: PASS).
- event bytes cost 0.0143; literals cost 0.9681 at 731,731/756,752 bytes.
- this trains only the event model; the frozen trunk supplies byte fallback, so the 48 MB case is a training-data trade, not a GPU OOM.

Took 16 s on one GPU (plus frozen-trunk eval).
