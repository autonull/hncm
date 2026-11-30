# 1,024-unit pack on code (T12b): more copy, worse bpb

Status: 2026-11-30. One paid run, one seed. The 1,024 pack raises
coverage but loses on both the registered B/decision gate and the
corrected charged-bpb gate. Keep the 512 pack.

## Setup

Same code split as T12: 7,243,247 B train / 756,752 B held-out
(`corpus_sha 1ccd9ffc7f68`). 5.21M params (d256 l6), 8,000 steps,
n-gram span, joint head, seq 256, seed 0. The only change is
`active=1024`.

| pack | coverage | B/decision | payload bpb | shared bpb | pack B |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.620 | 1.7334 | 1.622 | 1.586 | 5,443 |
| 1,024 | **0.721** | **1.988** | 1.742 | 1.858 | 10,942 |

- The 1,024 run round-trips the full 756,752 B held-out slice exactly
  through the codec.
- Shared bpb is the frame plus header; the header embeds the pack.

## Gate

Registered: `copy > 0.620 and B/decision <= 1.7334`.

| clause | value | verdict |
|---|---:|---|
| copy > 0.620 | 0.721 | PASS |
| B/decision <= 1.7334 | 1.988 | **FAIL** |

The B/decision ceiling is invalid for a larger pack: longer units raise
B/decision by construction. Re-registered as `copy > 0.620 at charged
bpb <= 1.586`:

| clause | value | verdict |
|---|---:|---|
| copy > 0.620 | 0.721 | PASS |
| charged bpb <= 1.586 | 1.858 | **FAIL** |

## Verdict

- More coverage does not buy a cheaper codec. The 1,024 pack copies
  0.101 more bytes but costs 0.272 more charged bpb and 0.255 more
  B/decision.
- The likely cause is capacity: the same 5.21M model now scores twice
  the symbols. The run is underfit, not misconfigured; the 512 recipe
  is the Pareto point at this parameter count.
- Keep 512. A 1,024 pack would need a larger pointer, which is a
  different arm, not a pack swap.

## Caveats

- One seed, one 8k-step fit, no learning-rate or capacity sweep.
- The full 756,752 B slice round-trips exactly; the 50k-unit proof in
  the training run is a prefix of it.
- The 512 baseline is the two-seed shipped run; the 1,024 run is one
  seed.

## Reproduce

Run (local, gitignored): `runs/concept-pointer-code-p5m-s8000-a1024`.

```bash
cd cml
uv run cml train --units codec --corpus code --model pointer \
  --params 5000000 --active 1024 --steps 8000 --concept-seq 256 \
  --tag a1024
uv run cml pointer-codec roundtrip \
  --run concept-pointer-code-p5m-s8000-a1024
```
