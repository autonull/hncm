# Literal LM: event-conditioned byte fallback

- code corpus `7ae9de7b4a15`, train 2,000,000 B, held-out 100,000 B
- library 300 templates; vocab 3,010; 99,243 held-out literal bytes
- trunk d256 x 12 layers x 4 heads, seq 256, batch 32, 4000 steps
- mixed: template and fill ids; ablated: one EVENT token and byte fallback for every fill
- reference trunk `codec-byte-model-code-756752-d448-l8-q2048`: 1.1090 bpb

| arm | literal bpb | total bpb | params | seconds |
|---|---:|---:|---:|---:|
| mixed | 3.7256 | 3.7119 | 10,301,440 | 135.5 |
| ablated | 3.6218 | 3.5957 | 10,301,440 | 124.5 |
| byte | 3.3694 | 3.3694 | 9,596,416 | 124.7 |

## Read

- mixed total bpb vs trunk: **-2.6028** (gate +0.03 regression: MISS).
- event context changes literal bits by **-0.1038 bpb**.
- this is a small control model, not the 30-60M T3a run; the ablation isolates structural memory at equal size and steps.

Took 385 s on one GPU.
