# TODO16 — the pack plan, sequenced

Status: 2026-12-04. **This file is self-contained; there is no
handoff.** Read `colib/README.md` for the goal; this file is the plan;
`TODO15.md` is the A+B record, the C curve, and the cross-domain
control; `products/struct-lm/` is the product; `IDENTITY.md` is the
primitive cards.

The North Star is unchanged: a 1B byte-native LM that matches BPE on
text and beats it on code at equal compute, with exact spans and a short
install. The plan is the sequence of gates below; do them in order and
stop at the first failure.

## 0. Where we are (the base, done at 2 seeds unless noted)

| rung | pack | byte | charged | status |
|---|---:|---:|---:|---|
| A: 5M / 32 MB code | 1.2643 / 1.2637 | 1.3273 / 1.3264 | **−0.0615 / −0.0612** | done |
| B: 20M / 90 MB text | 1.4732 / 1.4661 | 1.5685 / 1.5595 | **−0.0949 / −0.0930** | done |
| B: 20M / 32 MB code | 1.0637 / 1.0640 | 1.1183 / 1.1188 | **−0.0531 / −0.0533** | done |
| 1,024 pack, 90 MB text | 1.4542 / 1.4542 | 1.5685 / 1.5595 | **−0.1123 / −0.1033** | done |
| 4,096 pack, 90 MB text | 1.4542 (1 seed) | 1.5685 | −0.1063 | done, saturates |
| C curve: 98 / 250 / 500M tok | — | — | −0.0949 / −0.0704 / −0.0571 | done, erodes |

Other established facts:

- **Nested**: the 256 pack is exactly the first 256 entries of the
  1,024 pack; sizes are a prefix chain.
- **Seed spread**: the 1,024 pack is `1.4542` at both seeds (<0.001).
- **Cross-domain**: the text pack wins text by `+0.0509` at matched
  32 MB; on code it is generic (`+0.0033`).
- **Install**: 5k, 2 seeds, `1.2400 / 1.2434` (133–140% of the gain);
  1k fails (`1.3654`); the 1k selector fails (`1.6598`).
- **Tests**: `126 passed`; ruff clean.
- **Saturation**: 1,024 is the sweet spot; 4,096 adds no payload and
  costs more; 16,384 is cancelled.

## 1. Environment and rules

- One RTX 3080 (10 GB), 31 GB RAM. **One GPU job at a time.**
- Pack induction is CPU/memory-heavy. Do not run a 90 MB induction with
  pytest or another heavy job; it OOMs. Check `free -g` first.
- The server restarts. The induction is resumable per span length via
  `runs/cand-*.json`; do not re-run completed lengths.
- Reuse the byte controls (A0 and B0); do not re-run them.
- The `--init` base must match the model architecture: the 5M base is
  `a0-byte-s0`; the 20M base is `b0-text-s0`.
- 2 seeds for a headline; 1 seed for a screen. No test tuning. No push.

## 2. The portfolio and the tiers

| bet | question | gate | cost | status |
|---|---|---|---|---|
| **P** size ladder | does more spans pay? | **closed**: saturates at 1,024 | — | done |
| **R** router | does routing beat the best single? | ≥0.005 at 20M / 90 MB | ~3 min | **next** |
| **B** BPE | does the pack beat a matched BPE? | ≥0.01 text, ≥0.03 code | ~1 h | todo |
| **T** temporal | does a decayed pack delete/migrate? | removed domain ±0.02 | ~10 min | todo |
| **F** closed-form | does a ridge install recover ≥50%? | ≥50%, exact | CPU minutes | todo |
| **S** scale | does 1,024 hold at 500M; then 1B? | no erosion; BPE parity | ~34 min; 5.5 days | gated |

Tiers: **usable** = the 1,024 pack, exact, charged ≤ byte −0.03,
install 5k (**done, 2 seeds**). **Remarkable in some form** = a router
win **or** a BPE win, plus the install/deletion (**router/BPE next**).
**Breakthrough** = 1,024 holds at 500M, then the 1B on 8×A100.

## 3. The sequence (do in order)

### Step 0 — repo check (done, 0 min)

```bash
cd cml && uv run pytest tests -q      # 126 passed
git status --short                    # clean; do not push
```

### Step 1 — router (next, ~3 min)

Route 256 / 1,024 per 4 KB block: pick on the first half, score the
second. Compare to 1,024 alone. Gate: ≥0.005. It uses
`structlm.nested`; no new training. If it loses, drop the router.

### Step 2 — BPE baseline (~1 h)

A matched token baseline at 20M / 90 MB; the only North Star
comparison. Gate: the pack ≥0.01 text and ≥0.03 code. If BPE wins, the
North Star is not reachable by this route; publish A+B. If the pack
wins, the 1B is justified.

### Step 3 — 20M selector (~5 min)

Frozen trunk, only ψ, 5k steps from `runs/struct-lm-b0-text-s0`:

```bash
uv run cml struct-lm --corpus enwik8_100m \
  --pack runs/a02-256-text/artifacts/pack.bin \
  --init runs/struct-lm-b0-text-s0 --freeze-trunk \
  --train-bytes 100000000 --test-bytes 10000000 --d 384 --layers 8 \
  --rope --dropout 0.1 --steps 5000 --seed 0 --tag n1-selector-5k-s0
```

Gate: ≥50% of the 1,024 gain, exact. This is the pure-plasticity test.

### Step 4 — T / F (~10 min)

Temporal decay (delete/migrate) and closed-form (ridge) install. The
artifact gates; independent of the quality gate. T: removed domain
±0.02; F: ≥50% of the 5k gain.

### Step 5 — S: 1,024 at 500M (~34 min)

One seed, 2 arms, the 1,024 pack at 500M tokens. Gate: the gap does not
erode from the B −0.0949 / −0.1033. If it holds, the 1B is justified;
if it erodes, no 1B.

### Step 6 — the 1B (8×A100, ~5.5 days)

Only after Step 5. Gate: the 1B matches BPE on text, beats it on code,
with exact spans. This is the North Star; not on one 3080.

## 4. The done commands (do not re-run)

```bash
# A (done)
uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
  --train-bytes 32000000 --test-bytes 756752 --d 256 --layers 6 \
  --steps 10000 --batch 32 --seq 256 --seed $s --tag a1-p256-s$s
uv run cml struct-lm --byte-only --train-bytes 32000000 \
  --test-bytes 756752 --d 256 --layers 6 --steps 10000 --batch 32 \
  --seq 256 --seed $s --tag a0-byte-s$s

# B text pack (1,024; done; do not re-run)
uv run cml struct-pack --corpus enwik8_100m --train-bytes 100000000 \
  --test-bytes 10000000 --units 1024 --min-count 16 \
  --out runs/a02-1024-text
uv run cml struct-lm --corpus enwik8_100m \
  --pack runs/a02-1024-text/artifacts/pack.bin --train-bytes 100000000 \
  --test-bytes 10000000 --d 384 --layers 8 --rope --dropout 0.1 \
  --steps 6000 --batch 32 --seq 512 --seed $s --tag p1024-text-s$s

# the byte control: same config, --byte-only, tag b0-text-s$s
# seed 0 = 1.5685, seed 1 = 1.5595 (reuse)
```

## 5. The screen protocol (resourceful)

A screen ranks; it is not a headline. The cheapest valid screen is
1 seed, A scale, 3000 steps, a fixed 1 MB eval slice, and a 9 MB pack
sample (~3 min). Promote only at ≥0.005 (twice the seed noise).

| stage | scale | seeds | steps | eval | pack | cost |
|---|---|---:|---:|---|---:|---:|
| screen | 5M / 32 MB | 1 | 3000 | 1 MB fixed | 9 MB | ~3 min |
| confirm | 20M / 90 MB | 2 | 6000 | 10 MB | 90 MB | ~28 min |
| curve | 20M / 500M tok | 1 | 15259 | 10 MB | 90 MB | ~34 min |
| scale | 20M / 1B tok | 1 | 61035 | 10 MB | 90 MB | ~2.3 h |

Cannot be shortened: the headline (2 seeds, full test), the BPE
baseline, the exact round-trip, the 500M point, the 1B.

## 6. Evidence index

- `cml/reports/STRUCT-LMa1-p256-s0.md`, `...-s1.md` — A.
- `cml/reports/STRUCT-LMb1-text-s0.md`, `...-s1.md` — B text.
- `cml/reports/STRUCT-LMb1-code-s0.md`, `...-s1.md` — B code.
- `cml/reports/STRUCT-LMp1024-text-s0.md`, `...-s1.md` — the 1,024 lever.
- `cml/reports/STRUCT-LMp4096-text-s0.md` — saturation.
- `cml/reports/STRUCT-LMc1-text-250m-s0.md`, `...-500m-s0.md` — C curve.
- `cml/reports/STRUCT-LMx-text32-on-text-s0.md` — the pack swap.
- `products/struct-lm/README.md`, `IDENTITY.md` — the product.

## 7. One sentence

The pack is a real 20M vocabulary win; 1,024 is the sweet spot; the
router and the BPE baseline are the next two gates; the 1B needs 8×A100,
and nothing before Step 5 justifies it.
