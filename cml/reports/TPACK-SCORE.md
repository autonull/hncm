# Pack install transfer

- installed pack `/tmp/t2a.tpack` (sha256 `c4b7bc7b56da264c`): 1,856 templates, 4,869 fills
- repo `/home/me/hncm/cml`: A 16 files/481,875 B (pack source); B train 12 files/195,440 B, B test 6 files/79,559 B
- scores: frozen trunk literal bits; the pack table is not charged.

| arm | coverage | exact lines | literal share | literal bpb | decisions/B | net bpb |
|---|---:|---:|---:|---:|---:|---:|
| empty | 0.000 | 0.000 | 1.000 | 1.078 | 1.000 | 1.078 |
| own | 0.252 | 0.178 | 0.748 | 0.917 | 0.567 | 1.119 |
| install | 0.256 | 0.182 | 0.744 | 0.915 | 0.554 | 1.116 |

- install literal gain vs empty: **+0.163 bpb** (gate >= 0.15: pass)
- B's own pack literal gain: +0.161 bpb
- install vs B's own pack: +0.002 bpb
- net bpb after flat fill costs: -0.038 bpb (negative for short fills)
