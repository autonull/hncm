# One-hour result: the concept pointer wins on code at equal parameters

Status: 2026-11-29. Two pointer seeds, one split, existing byte
baseline. This is a mechanism result, not the full E0 gate. It took
minutes, not weeks.

## Result

Same corpus (`code` sha `1ccd9ffc7f68`), same 7.24 MB train split, same
756,752 B held-out slice. Parameter-matched models:

| model | params | payload bpb | charged bpb | decisions/B | exact copy |
|---|---:|---:|---:|---:|---:|
| byte trunk `d256 l6` | 4.864 M | 1.693 | **1.694** | 1.000 | — |
| pointer 256 pack | 5.208 M | 1.692 | 1.722 | 0.676 | 0.453 |
| pointer 512 seed 0 | 5.208 M | 1.530 | 1.666 | 0.577 | 0.617 |
| **pointer 512 seed 1** | **5.208 M** | **1.503** | **1.639** | **0.577** | **0.617** |
| pointer 512 mean (seq 256) | 5.208 M | 1.516 | 1.652 | 0.577 | 0.617 |
| pointer 512 q512 seed 0 | 5.208 M | 1.555 | 1.586 | 0.577 | 0.617 |
| **pointer 512 q512 seed 1** | **5.208 M** | **1.539** | **1.561** | **0.577** | **0.617** |
| **pointer 512 q512 mean** | **5.208 M** | **1.547** | **1.573** | **0.577** | **0.617** |

- Charged bpb = frame bits + pack bits, over held-out bytes. Weights are
  not charged, as in LLM economics.
- The two seq-256 seeds beat the byte trunk; their mean is **0.041 bpb
  better**. The seed range is 1.639–1.666.
- The **q512 mean is 1.573** across two seeds (1.561–1.586):
  **0.121 bpb better** than the byte trunk, passing the strong −0.10
  gate on both seeds.
- The 512 pointer uses **0.577 decisions/byte** versus 1.000: **1.73x
  fewer sequential steps**, or **1.62x fewer analytic forward
  FLOPs/byte** (`0.577 × 5.208/4.864`).
- The 756,752 B round-trip is exact; 0.617 of bytes are verified pack
  spans.
- The 256 pack loses; the 512 pack is the first pack that pays.
- **Gate check:** seq-256 misses the strong −0.10 gate (measured
  −0.041). q512 passes it on both seeds (−0.108, −0.133). The minimum
  parity gate (+0.03) is met by all four.
- The compact frame header (one shared last-chunk length + one 2-byte
  segment length per window) is what moves q512 from 1.622 to **1.573
  mean**. The old per-window 6-byte header was the defect.
- Runs: `runs/concept-pointer-code-a512-s8000` (seed 0),
  `...-seed1` (seed 1), `runs/colib-joint-a512-q512-s8000` (q512 seed
  0), `runs/colib-joint-a512-q512-s8000-seed1` (q512 seed 1), all local
  and gitignored. The lexicon SHA is identical: `e7d0514b…`.

The q512 result is no longer a small win: **0.121 bpb at 1.73x fewer
decisions on two seeds**, exact. The 1.265 bpb figure in earlier notes
is a 19.5M trunk trained on 48 MB, not an equal-parameter baseline. Do
not compare the 5.2M pointer to it.

## What this proves

1. **The concept channel is not decorative on code.** At ~5M params
   the q512 model beats the byte transformer by **0.121 bpb mean on two
   seeds**, and the seq-256 seeds beat it by 0.041 mean; all cut
   decisions per byte.
2. **The pack pays.** 512 units (5,443 B) turn a 1.722 bpb loss at 256
   into a 1.573 q512 mean at 512.
3. **Exactness is compatible with the win.** The same model round-trips
   the held-out slice exactly; copied bytes are verified spans.
4. **The mechanism is cheap to test.** Two 12-minute q512 runs and
   existing runs answer the strong code gate.

## What this does not prove

- No generation-quality pass. The probe below still fails.
- No JSON/TOML or text result. The claim is code-only.
- No scale test. The 20M pointer is 1.488 payload bpb, but its byte
  baseline is a different corpus and training set.
- No training-compute match. The byte trunk trained longer; parameter
  count is the controlled variable.
- No wall-clock claim. FLOPs/byte is analytic.

## Generation probe (negative)

Free sampling still fails, but the window-reset defect is fixed:

- 5.2M seq-256, 48 samples at 1 KB: **1/48** parse.
- 5.2M q512 seed 0, 16 samples at 1 KB: **2/16** parse.
- 5.2M q512 seed 1, 16 samples at 1 KB: **0/16** parse.
- 4 KB samples, trimmed to the longest blank-line prefix: **2/4**.
- Parser-guarded decode, T=0.8, 4 prompts, both q512 seeds: **4/4**
  valid prefixes, 10–537 B.
- Tag coverage **1.000**; exact-copy fraction **0.24–0.56**.

Provenance and exact copy work at generation time. Free full-sample
syntax does not at 5.2M. A parser-guarded decode returns a valid prefix
4/4 at T=0.8, but the prefix is short. The remaining gap is exposure
bias and planning; typed holes are the next lever.

## Reproduce

```bash
cd cml
uv run cml pointer-codec roundtrip --run colib-joint-a512-q512-s8000
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000
uv run cml pointer-topk --run concept-pointer-code-a512-s8000
```

The byte baseline is `runs/codec-byte-model-code-756752` (`d256 l6`,
4.864 M params). Its recorded payload bpb on the same split is 1.6932.

## The next resourceful checks

1. **q512 seed 1, checkpointed:** train in the background with
   `checkpoint` every 500 steps; resume on interruption. One 12-minute
   run, not a blocking foreground wait.
2. **Source-replay pack adaptation:** 75:25 and 50:50 code:repo step
   ratios, select on held-out DL; target code within 0.03 of 1.639 while
   repo beats 2.069.
3. **Hole/constrained generation:** arity-0 free sampling is closed at
   2/16. Move to typed holes (E1) or a parser-guarded decode.

Do not re-run the byte baseline encode; its 1.6932 bpb is recorded on
the same split. Do not sweep temperature again; 48 samples found 1
parse.

The bpb minimum is met on code. Generation, text, and JSON remain open.
