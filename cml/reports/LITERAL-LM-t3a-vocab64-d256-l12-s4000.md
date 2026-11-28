# Literal LM: event-conditioned byte fallback

- code corpus `7ae9de7b4a15`, train 2,000,000 B, held-out 100,000 B
- library 300 templates; vocab 623; 99,243 held-out literal bytes
- trunk d256 x 12 layers x 4 heads, seq 256, batch 32, 4000 steps
- mixed: template and fill ids; ablated: one EVENT token and byte fallback for every fill
- reference trunk `codec-byte-model-code-756752-d448-l8-q2048`: 1.1090 bpb

| arm | literal bpb | total bpb | params | seconds |
|---|---:|---:|---:|---:|
| mixed | 3.5694 | 3.5462 | 9,690,368 | 155.2 |
| ablated | 3.5623 | 3.5368 | 9,690,368 | 143.4 |

## Read

- mixed total bpb vs trunk: **-2.4372** (gate +0.03 regression: MISS).
- event context changes literal bits by **-0.0071 bpb**.
- this is a small control model, not the 30-60M T3a run; the ablation isolates structural memory at equal size and steps.

Took 299 s on one GPU.
