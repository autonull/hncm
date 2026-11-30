# `pointer-adapt` — attach a domain pack in a short fit

Adapt the shipped cortex to a target domain with a 75:25 source-replay
fit; keep the pack, save a new run, verify exactness.

```bash
uv run cml pointer-adapt --base concept-pointer-code-a512-s8000 \
  --steps 1000 --mix 0.75 --out runs/adapt
uv run cml pointer-codec verify --run adapt --in repo_file.py
```

## Numbers

1,000 steps, batch 32, lr 1e-4, seed 0, **34 s**:
repo payload bpb **1.625 -> 1.287 (−21%)**; code **1.799 -> 1.793**
(−0.006); both slices **exact**. The adapted run still verifies (0.524
copy, 0 mismatches), completes (33 valid bytes), and prices novelty
(exact, 1.623 bpb) on one file.

## Honest claim

A new domain costs a fit, not a model run. Zero-shot install still
fails; one seed; the target is the repo split.

## Not this product

- Zero-shot pack swap: 1.44 bpb worse.
- Head-only fit: still loses (2.407).
- LoRA: the charged comparison stands in `RESULTS-GATES.md`.

Evidence: `colib/RESULTS-ADAPT.md`, `colib/RESULTS-GATES.md`.

## Evaluate
- **Unit:** payload bpb before/after on fixed slices.
- **Acceptance:** target falls, source within +0.03, both exact; measured -21% / -0.006.
- **Baseline:** the base run without a fit; one target (the repo split).
- **Cost:** 34 s, 1,000 steps; no model from scratch.
- **Fair read:** one seed, one target; zero-shot still fails; LoRA is not rerun on this metric.
- **Evidence:** `colib/RESULTS-ADAPT.md`, `RESULTS-GATES.md`.
