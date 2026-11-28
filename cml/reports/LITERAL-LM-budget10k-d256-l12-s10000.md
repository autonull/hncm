# Literal LM: event-conditioned byte fallback

- code corpus `7ae9de7b4a15`, train 2,000,000 B, held-out 100,000 B
- library 300 templates; vocab 3,010; 99,243 held-out literal bytes
- trunk d256 x 12 layers x 4 heads, seq 256, batch 32, 10000 steps
- mixed: template and fill ids; ablated: one EVENT token and byte fallback for every fill
- head: tied full-vocab softmax
- reference trunk `codec-byte-model-code-756752-d448-l8-q2048`: 1.1090 bpb

| arm | literal bpb | total bpb | params | seconds |
|---|---:|---:|---:|---:|
| mixed | 6.7130 | 6.6801 | 10,301,440 | 883.4 |
| byte | 6.6212 | 6.6212 | 9,596,416 | 292.5 |

## Read

- mixed total bpb vs trunk: **-5.5711** (gate +0.03 regression: MISS).
- one-arm run; ablation not compared.
- this is a small control model, not the 30-60M T3a run; the ablation isolates structural memory at equal size and steps.

Took 1176 s on one GPU.
