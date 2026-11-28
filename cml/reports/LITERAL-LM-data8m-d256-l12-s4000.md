# Literal LM: event-conditioned byte fallback

- code corpus `7ae9de7b4a15`, train 8,000,000 B, held-out 100,000 B
- library 1,398 templates; vocab 12,621; 97,814 held-out literal bytes
- trunk d256 x 12 layers x 4 heads, seq 256, batch 32, 4000 steps
- mixed: template and fill ids; ablated: one EVENT token and byte fallback for every fill
- head: tied full-vocab softmax
- reference trunk `codec-byte-model-code-756752-d448-l8-q2048`: 1.1090 bpb

| arm | literal bpb | total bpb | params | seconds |
|---|---:|---:|---:|---:|
| mixed | 1.6674 | 1.6609 | 12,761,856 | 125.1 |
| byte | 1.6385 | 1.6385 | 9,596,416 | 115.9 |

## Read

- mixed total bpb vs trunk: **-0.5519** (gate +0.03 regression: MISS).
- one-arm run; ablation not compared.
- this is a small control model, not the 30-60M T3a run; the ablation isolates structural memory at equal size and steps.

Took 241 s on one GPU.
