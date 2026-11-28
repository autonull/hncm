# Literal LM: event-conditioned byte fallback

- code corpus `7ae9de7b4a15`, train 2,000,000 B, held-out 100,000 B
- library 300 templates; vocab 3,010; 99,243 held-out literal bytes
- trunk d192 x 4 layers x 4 heads, seq 256, batch 32, 1000 steps
- mixed: template and fill ids; ablated: one EVENT token and byte fallback for every fill
- head: dual (event softmax plus a 256-way byte head)
- reference trunk `codec-byte-model-code-756752-d448-l8-q2048`: 1.1090 bpb

| arm | literal bpb | total bpb | params | seconds |
|---|---:|---:|---:|---:|
| mixed | 3.7895 | 3.7895 | 2,452,992 | 12.8 |
| ablated | 3.5810 | 3.5810 | 2,452,992 | 13.6 |

## Read

- mixed total bpb vs trunk: **-2.6805** (gate +0.03 regression: MISS).
- event context changes literal bits by **-0.2085 bpb**.
- this is a small control model, not the 30-60M T3a run; the ablation isolates structural memory at equal size and steps.

Took 26 s on one GPU.
