# Event LM pilot: template events, SFT, DPO, and the fill pointer

- code corpus `7ae9de7b4a15`, train 2,000,000 B, held-out 100,000 B
- library 18,925 templates + 9,419 fills
- train 54,876 events; new fill combinations are held out by construction
- trunk d192 x 4 layers x 4 heads, seq 128, batch 32, 300 steps; fill pointer 300 steps, lr 0.001

| arm | fill accuracy | new combinations | bits/byte | params |
|---|---:|---:|---:|---:|
| template-event (SFT) | 0.122 | 0.036 | 1.799 | 7,243,392 |
| template-event + same-kind pointer (0 steps, top-4) | 0.249 | 0.261 | 1.799 | 7,317,120 |
| template-event + learned pointer (top-1) | 0.146 | 0.155 | 1.799 | 7,317,120 |
| template-event + learned pointer (top-4) | 0.271 | 0.287 | 1.799 | 7,317,120 |
| slot-count | 0.120 | 0.001 | nan | 0 |
| type-count | 0.073 | 0.014 | nan | 0 |

## Read

New combinations are fills that occur in a template slot in test but never in that slot in train. The fill value itself appears in other slots, so the arm must reuse content, not memorize the pair.
The new-combination column has 1,080 fills.
- On new combinations the event arm scores 3.6%; type-count scores 1.4%. The fill pointer below restricts selection to the same-kind candidates; that restriction, not a larger fill softmax, is the lever.

## Copy pointer

- exact fill in prior context: **0.751** (the ceiling for a zero-training pointer)
- most recent same-kind fill: 0.099 (a trivial pointer policy)
- SFT fill accuracy: 0.122

## Fill pointer

- same-kind in-context ceiling: **0.455** of test fills have an exact prior value of the same kind inside the 128-token window (the full stream holds 0.751)
- SFT on that subset: 0.213
- zero-training pointer (SFT restricted to the candidates): top-1 0.238 on the subset, top-4 0.492; combined top-4 **0.249** (+0.127)
- learned pointer: top-1 0.247 on the subset, top-4 0.534; combined top-1 **0.146** (+0.024), top-4 **0.271** (+0.150)
- the learned head beats identity by +0.009 top-1 and +0.042 top-4 on the subset; the candidate restriction supplies the rest
- the trunk is frozen during pointer training, so bits/byte is unchanged (1.799); a top-4 index costs 2 bits per pointed fill
- the encoder verifies the pointed bytes, so every accepted pointer is exact

Gate (learned top-1, +0.100): FAIL; gate (same-kind top-4 verified, 2 bits): PASS.

Took 15 s on one GPU.
