# Pack install transfer

- installed pack `/tmp/rd1a.tpack` (sha256 `1dff8c97c9a61b11`): 3,452 templates, 3,999 fills
- repo `/tmp/rd1b`: A 16 files/197,023 B (pack source); B train 5 files/140,803 B, B test 3 files/12,543 B
- scores: frozen trunk literal bits; the pack table is not charged.

| arm | coverage | exact lines | literal share | literal bpb | decisions/B | net bpb |
|---|---:|---:|---:|---:|---:|---:|
| empty | 0.000 | 0.000 | 1.000 | 1.107 | 1.000 | 1.107 |
| own | 0.205 | 0.204 | 0.795 | 0.989 | 0.643 | 1.181 |
| install | 0.199 | 0.188 | 0.801 | 1.016 | 0.666 | 1.196 |

- install literal gain vs empty: **+0.091 bpb** (gate >= 0.15: miss)
- B's own pack literal gain: +0.118 bpb
- install vs B's own pack: -0.027 bpb
- net bpb after flat fill costs: -0.089 bpb (negative for short fills)
