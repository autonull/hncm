# E0 code scale: the 5M pointer win reverses at 20M

Status: 2026-11-30. One seed, one 7.24 MB code split. This is the E0
code arm at 20M. The 512 pointer loses to a byte trunk at the same
parameters, after winning at 5M. The equal-quality claim is dead at
this data scale.

## Setup

Same corpus for every arm: the `CONCEPT-POLICY` code split, 7,243,247 B
train / 756,752 B held-out (`corpus_sha 1ccd9ffc7f68`). Seq 256 for the
byte trunks, seq 512 for the shipped q512 pointer, batch 32, seed 0.
Byte trunks are `cml base`; the pointer is the 512 pack, n-gram span
input, joint head, last-chunk frame.

| arm | params | steps | teacher bpb | frame bpb | charged bpb | dec/B | copy |
|---|---:|---:|---:|---:|---:|---:|---:|
| byte d256 l6 (5M) | 4.86 M | 3,092 s | 1.6932 | — | 1.6932 | 1.000 | — |
| pointer q512 5M seed 0 | 5.27 M | 8000 | 1.5007 | 1.5282 | 1.5863 | 0.577 | 0.620 |
| pointer q512 5M seed 1 | 5.27 M | 8000 | 1.4748 | 1.5030 | 1.5611 | 0.577 | 0.620 |
| byte d448 l9 (20M) | 21.94 M | 6000 | **1.5501** | — | **1.5501** | 1.000 | — |
| pointer q512 20M | 20.14 M | 8000 | 1.5894 | 1.6152 | **1.6733** | 0.577 | 0.620 |
| pointer q256 20M (aux) | 20.02 M | 6000 | 1.5759 | 1.6361 | 1.6942 | 0.577 | 0.620 |

- Charged bpb is frame payload + frame header; the 5,493 B header
  embeds the 5,443 B pack. Do not add the pack twice.
- The 20M q256 row is an auxiliary run; it also loses, so the reversal
  is not a seq-512 artefact.
- Both 20M pointer runs round-trip exactly; the q512 run copies 0.620
  of the bytes and decodes all 756,752 B.

## Gate

`G0 code: charged bpb <= equal-param baseline - 0.10`

| scale | baseline | pointer | delta | verdict |
|---|---:|---:|---:|---|
| 5M | 1.6932 | 1.5737 | **-0.1195** | PASS |
| 20M | 1.5501 | 1.6733 | **+0.1232** | **FAIL** |

- The 20M parity gate (+0.03) also fails: 1.6733 vs 1.5801.
- On the teacher metric the 20M pointer is 1.5894, +0.039 above the
  byte trunk: it still misses parity.

## Cause

The 20M pointer overfits. Its last-50 train loss is 0.917 versus 1.033
and 1.059 for the two 5M seeds, while its held-out bpb rises from
1.50 to 1.59. The byte trunk reaches a lower train loss (0.466) yet
holds 1.550 on held-out bytes; the pointer's selection head does not.
The 7.24 MB train split is the binding constraint.

## Verdict

- The 5M code win is a small-data result, not a scale result. At 20M
  on the same split the sign reverses.
- E0 fails on both axes: code scale (+0.123) and text (+0.127
  equal-param, +0.099 equal-FLOPs; `RESULTS-TEXT.md`). The equal-quality
  LM claim is dead at 7-10 MB of training data.
- Per the kill rule: keep the exact-memory products (P2 pack adapter,
  P3 provenance, P5 fast decode) and publish the negative. Do not open
  typed holes or the librarian on this axis.
- The 512 exact codec still ships: 0.620 copy, 1.7334 B/decision,
  exact round-trip. It is a compression and provenance product, not a
  bpb-parity claim.

## Caveats

- One seed at 20M. The 5M result has two seeds; the reversal is one
  seed and one split.
- The 20M byte trunk trained 6000 steps, the pointer 8000; the step
  advantage favors the pointer, and it still loses.
- The byte trainer differs from the 5M `byte-model` trainer; the 20M
  baseline could move by a few hundredths, not by 0.12.
- Params are 20.14 M (pointer) versus 21.94 M (byte); the byte has 9%
  more. No regularization or dropout sweep. A tuned pointer could
  narrow the gap; the pre-registered gate did not include tuning.

## Reproduce

Runs (local, gitignored): `runs/base-byte-code-p20m-s0`,
`runs/concept-pointer-code-p20m-s8000`,
`runs/concept-pointer-code-p20m-s6000`,
`runs/colib-joint-a512-q512-s8000{,-seed1}`.

```bash
cd cml
uv run cml base --corpus code --params 20000000 --steps 6000
uv run cml train --units codec --corpus code --model pointer \
  --params 20000000 --active 512 --steps 8000 --concept-seq 512 --batch 32
uv run cml train --units codec --corpus code --model pointer \
  --params 20000000 --active 512 --steps 6000 --concept-seq 256 --batch 32
uv run cml pointer-codec roundtrip --run concept-pointer-code-p20m-s8000
```
