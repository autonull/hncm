# H-NCM struct-lm — session handoff

Status: 2026-12-04. Fresh session: read, in order, `colib/README.md`
(the goal), `TODO16.md` (the portfolio and success tiers), `TODO15.md`
(the A+B record, C curve, cross-domain control), `products/struct-lm/`
(the product sheet), `products/struct-lm/IDENTITY.md` (the primitive
cards), then this file.

## 0. One sentence

A byte-native LM whose vocabulary is a learned, nested pack: A and B
pass at 2 seeds, the 1,024 pack is the sweet spot, and the 1B is not
reachable on one RTX 3080.

## 1. Environment

- One RTX 3080 (10 GB), 31 GB RAM, 21 GB free. One GPU job at a time.
- Pack induction is CPU/memory-heavy. Do **not** run a 90 MB induction
  with pytest (or another 90 MB job) concurrently; it OOMs.
- The server restarts. The induction is resumable per span length via
  `runs/cand-*.json`; do not re-run completed lengths.
- `uv run pytest tests -q` → **126 passed**; `ruff` clean.
- `runs/` is gitignored; reports and plans are tracked.
- `git status` should be clean; never push.

## 2. What is done

- **A** (5M / 32 MB code, 2 seeds): 1.2643/1.2637 vs 1.3273/1.3264;
  charged −0.0615/−0.0612; exact.
- **B** (20M / 90 MB text; 32 MB code, 2 seeds): text 1.4732/1.4661 vs
  1.5685/1.5595, charged −0.0949/−0.0930; code 1.0637/1.0640 vs
  1.1183/1.1188, charged −0.0531/−0.0533; exact.
- **Pack size** (2 seeds, text): 1,024 = 1.4542/1.4542 vs 1.5685/1.5595,
  charged −0.1123/−0.1033 (mean −0.1078); 256 → 1,024 buys −0.0138
  charged; 4,096 = 1.4542 (1 seed, equal; charged −0.1063, worse);
  saturates at 1,024; seed spread < 0.001.
- **C curve** (1 seed): −0.0949 → −0.0704 → −0.0571 at 98 / 250 / 500M
  tokens; the gap erodes; no data scaling law.
- **Cross-domain**: text pack on text +0.0509 at matched 32 MB; on code
  +0.0033 (generic).
- **Install**: 5k, 2 seeds, 1.2400/1.2434 (133–140% of the gain); 1k
  fails (1.3654); 1k selector (1.6598) fails.
- **Artifact**: nested packs (256 = the first 256 of 1,024); the product
  sheet; P10; the identity cards.
- **Tests**: 126.

## 3. What is not done

- **R router** (next, ~3 min): route 256/1,024 per block; compare to the
  1,024 single model.
- **B BPE baseline** (~1 h): a matched token baseline at 20M / 90 MB; the
  only North Star comparison.
- **T decay** (~10 min): temporal ψ; deletion/migration.
- **F closed-form** (CPU minutes): a ridge install.
- **S** 1,024 at 500M tokens (~34 min); the 1B on 8×A100 (~5.5 days).
- **20M selector** (frozen trunk, 5k, ~5 min) from `runs/struct-lm-b0-text-s0`.
- A2 frozen copy, A3 BPE.

## 4. Exact commands

```bash
# tests (CPU)
cd cml && uv run pytest tests -q           # 126 passed

# A rung (already done; do not re-run)
uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
  --train-bytes 32000000 --test-bytes 756752 --d 256 --layers 6 \
  --steps 10000 --batch 32 --seq 256 --seed $s --tag a1-p256-s$s
uv run cml struct-lm --byte-only --train-bytes 32000000 \
  --test-bytes 756752 --d 256 --layers 6 --steps 10000 --batch 32 \
  --seq 256 --seed $s --tag a0-byte-s$s

# B text pack (1,024; 2 seeds done; do not re-run)
uv run cml struct-pack --corpus enwik8_100m --train-bytes 100000000 \
  --test-bytes 10000000 --units 1024 --min-count 16 \
  --out runs/a02-1024-text
uv run cml struct-lm --corpus enwik8_100m \
  --pack runs/a02-1024-text/artifacts/pack.bin --train-bytes 100000000 \
  --test-bytes 10000000 --d 384 --layers 8 --rope --dropout 0.1 \
  --steps 6000 --batch 32 --seq 512 --seed $s --tag p1024-text-s$s
# byte control: same config, --byte-only, tag b0-text-s$s
# seed 0 = 1.5685, seed 1 = 1.5595 (reuse; don't re-run)

# screen (A, 1 seed, 3000 steps, 1 MB fixed eval)
uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
  --train-bytes 32000000 --test-bytes 756752 --d 256 --layers 6 \
  --steps 3000 --batch 32 --seq 256 --seed 0 --tag screen-<name>

# 20M selector (pure plasticity; same arch as the base!)
uv run cml struct-lm --corpus enwik8_100m \
  --pack runs/a02-256-text/artifacts/pack.bin \
  --init runs/struct-lm-b0-text-s0 --freeze-trunk \
  --train-bytes 100000000 --test-bytes 10000000 --d 384 --layers 8 \
  --rope --dropout 0.1 --steps 5000 --seed 0 --tag n1-selector-5k-s0
```

The `--init` base must match the model architecture: the 5M base is
`a0-byte-s0`; the 20M base is `b0-text-s0`. A mismatch fails fast.

## 5. Next action

1. **Router** (~3 min): implement `structlm.nested` routing; for each
   4 KB block, pick the 256 or 1,024 model on the first half and score
   the second; compare to 1,024 alone.
2. **BPE** (~1 h): a matched token baseline; compare to the pack.
3. **20M selector** (~5 min): frozen trunk, only ψ; the plasticity test.
4. **T / F** (~10 min): decay and closed-form; the artifact.
5. **S** (~34 min): 1,024 at 500M; the 1B only on 8×A100.

## 6. Pitfalls

- **Memory**: the 90 MB induction + pytest OOMs; free memory; one heavy
  job at a time.
- **Restarts**: the per-length cache resumes; don't re-run completed
  lengths; the candidate cache is `runs/candidates-*.json`.
- **Reuse the byte controls**: A0 and B0 are fixed; don't re-run them.
- **The 4,096 saturation**: don't re-run 16,384; the 1,024 stands.
- **No test tuning**: fixed eval slices; 2 seeds for the headline.
- **The screen is a ranking**, not a headline; promote at ≥0.005.

## 7. Repo state

- Last commits: `e376b0d` (the 1,024 2-seed result), `032ecea` (the
  Computronium absorption), `b0766f3` (the tiers), `40443b9` (saturation),
  `796d46c` (the portfolio), `017b006` (nested eval), `2095e4c`
  (per-length resume), `6a2bd1f` (candidate cache).
- `TODO16.md` is the plan; `TODO15.md` is the record;
  `products/struct-lm/` is the product; this file is the handoff.
- Working tree should be clean; no push.
