# Literal LM: event-conditioned byte fallback

- code corpus `7ae9de7b4a15`, train 2,000,000 B, held-out 100,000 B
- library 300 templates; vocab 3,010; 99,243 held-out literal bytes
- trunk d192 x 4 layers x 4 heads, seq 256, batch 32, 1000 steps
- mixed: template and fill ids; ablated: one EVENT token and byte fallback for every fill
- reference trunk `codec-byte-model-code-756752-d448-l8-q2048`: 1.1090 bpb

| arm | literal bpb | total bpb | params | seconds |
|---|---:|---:|---:|---:|
| mixed | 3.3165 | 3.3006 | 2,403,840 | 14.8 |
| ablated | 3.3726 | 3.3497 | 2,403,840 | 14.4 |
| byte | 3.2805 | 3.2805 | 1,875,072 | 14.3 |

## Read

- mixed total bpb vs trunk: **-2.1916** (gate +0.03 regression: MISS).
- event context changes literal bits by **+0.0561 bpb**.
- this is a small control model, not the 30-60M T3a run; the ablation isolates structural memory at equal size and steps.

Took 44 s on one GPU.
