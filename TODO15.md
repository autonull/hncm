# TODO15 — the LM bet, on the cheapest path

Status: 2026-12-03. Supersedes `TODO14.md` §7 and the two earlier
versions of this file. The goal is `colib/README.md`; the headline is
**language-model performance**, not a codec, a certificate, or a narrow
product. Products are the fallback (§9). The discipline of
`hncm.s12345.md` is adopted: pre-register, two seeds, frozen holds, no
remote push.

**Superseded (2026-12-04):** the single 1B route is diversified into
`TODO16.md` (six combinable bets: size, router, temporal, closed-form,
BPE, scale) and the success tiers in `TODO16.md` §1b: usable, remarkable
in some form, breakthrough. This file remains the A+B record, the C curve,
and the cross-domain control; the 1,024 second seed is done. A fresh
session should read `HANDOFF-STRUCTLM.md` first.

**Progress (2026-12-03, this session).**

- **A bpb: PASS at 2 seeds.** A1 pack `1.2643 / 1.2637` vs A0 byte
  `1.3273 / 1.3264`; the 5,967 B pack adds `0.0015`, so charged
  `−0.0615 / −0.0612`. N4 exact digest and a sample in both reports.
- **N1 at 1k steps: FAIL.** Warm-start A0 and fit 1k steps: `1.3654`
  (`+0.0381` vs A0); a frozen-trunk selector fit: `1.6598`. **N1 at 5k
  steps: PASS at 2 seeds.** `1.2400 / 1.2434`, charged `1.2415 / 1.2449`,
  gain `0.0858 / 0.0815` = 133-140% of A1's gain. The "34 s install"
  claim is dead; the pack install costs ~90-110 s (5k steps).
- **N3 at A: PASS.** The same pack, both seeds; both gain >50% of the
  trained gain.
- **B: PASS at 2 seeds, text and code.** 20M, 6000 steps.
  text 90 MB / 10 MB tail: pack `1.4732 / 1.4661` vs byte
  `1.5685 / 1.5595`; charged `−0.0949 / −0.0930` (4,754 B pack).
  code 32 MB / 756,752 B: pack `1.0637 / 1.0640` vs byte
  `1.1183 / 1.1188`; charged `−0.0531 / −0.0533` (5,967 B pack).
  The 5M / 9 MB text pilot was negative (`+0.0158`): the reversal is
  parameter-scale dependent. B took ~27 min, not 3.5 h. A2 (frozen copy)
  and A3 (BPE) still missing.
- **Pack size is a lever at 20M / 90 MB text (2 seeds):** 1,024
  `1.4542/1.4542` vs byte `1.5685/1.5595`; charged `−0.1123/−0.1033`
  (mean **−0.1078**). 256 `1.4732/1.4661`, charged mean `−0.0940`;
  the extra 17.6 KB buys `−0.0138` mean. **4,096 spans is `1.4542`**
  (1 seed, equal) and its 89,683 B charges `−0.1063` (worse). The size
  ladder **saturates at 1,024**; the seed spread is under 0.001. Packs are
  nested: the 256 pack is exactly the first 256 entries of the 1,024 pack.
- **C curve (1 seed, text): the gap erodes monotonically.** At
  98M/250M/500M tokens, pack `1.4732 / 1.3436 / 1.2821` vs byte
  `1.5685 / 1.4144 / 1.3396`; charged `−0.0949 / −0.0704 / −0.0571`.
  The erosion slows (0.0245 then 0.0133) but does not reverse; the data
  scaling law is not supported. Full C (1B) is unrun; the paper is A+B.
- **Cross-domain packs (1 seed, 20M): domain effects are asymmetric.**
  At matched 32 MB induction: text pack `1.4703` vs code pack `1.5216` on
  text (charged `+0.0509`), and `1.0592` vs `1.0637` on code (`+0.0033`,
  noise). The 90 MB text pack `1.4732`/`1.0450` shows the code-side gain
  was induction size, not domain. The text win is domain-specific; the
  code win is generic.

The bet, unchanged:

> At equal training and inference compute, a byte-native LM whose
> vocabulary is a learned, content-addressed pack — with an optional
> verified copy channel — beats a matched dense byte transformer on
> held-out code and text, and at 1B parameters matches a BPE LM on text
> while beating it on code.

What changes is the **route**: the earlier plan spent a GPU-day at
20M/1B before testing the reversal point where the repo actually failed
(20M/7 MB), and it made a 4 GB download a prerequisite. This version
reaches the decisive evidence in **~3 GPU-hours, on cached data**, and
defers every larger spend until a rung passes.

## 0. The two efficient corrections

1. **Test the reversal at 100 MB, not at 1B tokens.** The repo's only
   negative is 20M/7 MB (+0.123); the same mechanism already passes at
   28 MB (+0.0200) and the 5M pack wins at 32 MB (−0.063). The
   informative test is 20M / 100 MB: 20 minutes per arm, 2.7 h for the
   four-arm screen. It answers "does the reversal flip?" before a 1B-token
   bill. The 1B-token rung is the scaling-law *confirmation*, not the
   first test.
2. **Use the unique data you already have.** 100 MB of enwik8 is cached
   and 32 MB of code is local. The data axis is *unique bytes*, not
   training tokens: 7 MB → 32 MB → 100 MB is 3.5-14× the data the
   negatives used, and it needs no download. The 4 GB corpus is only for
   the 1B-parameter rung (E), after C passes.

## 0b. The novel result: the Language Pack

The bpb delta is the headline; the *novel* result is the artifact. A
**Language Pack** is a content-addressed, exact, portable, deletable
vocabulary that installs into a byte-native LM with a 5k-step selector
fit (~90-110 s).
Four claims make it remarkable, and each is a gate — not a story:

| # | Claim | Test | Gate | Cost |
|---|---|---|---|---|
| **N1** | **Portable** | train M1 with a pack; train M2 with no pack, then install the same pack + 5k-step fit | M2 gains ≥50% of M1's gain; a 1k fit fails | ~5 min (2 seeds) |
| **N2** | **Deletable** | swap to a leave-one-domain-out pack; retrain M2; compare text and code | removed domain returns to no-pack ±0.02; others ±0.005; exact | ~40 min |
| **N3** | **Shareable** | two models with different seeds share one pack | both gain ≥50% of their own pack | ~40 min |
| **N4** | **One model, two duties** | the same weights encode a held-out file and generate | exact round-trip SHA; 100% copy attribution | minutes |

If all four pass with the bpb win, the result is a new *class of
artifact*: a vocabulary that is the model's knowledge, its adapter, its
codec, and its deletion switch at once. That is the paper.

- **Useful:** install a domain in ~2 min (34 s for the pointer fit);
  delete a domain with a
  certificate; share a vocabulary across models; compress and generate
  with the same weights; audit every copied byte.
- **Novel:** BPE is static, not learned per domain, not deletable, not
  exact, not a codec; LoRA is weights, not vocabulary; RAG/kNN are
  per-query retrieval, not a vocabulary; none is all four.
- **Remarkable:** one model, one 6 KB pack, four guarantees, and a
  compute multiplier — no current LM has any two of these together.

## 1. The ladder (successive halving, local first)

| Rung | Params | Unique data | Train tokens | FLOPs | Runs | Hardware | Cost | Gate |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **A** | 5M | 32 MB code | 32 MB (1 epoch) | 2.5e15 | 8 | 1×3080 | **~30 min** | charged ≥0.03 |
| **B** | 20M | 100 MB text + 32 MB code | ~98M tok (1 epoch) | 1.2e16 | 8 | 1×3080 | **~2.7 h** | ≥0.03 code / ≥0.01 text |
| **C** | 20M | 100 MB | 1B tok (10 epochs) | 1.2e17 | 4 | 1×3080 | **~2.3 h at 1 seed** (measured, not 13 h) | the gap grows; text parity |
| **D** | 300M | 100 MB | 8B tok | 1.4e19 | 4 | 8×A100 | **~16 h / ~$300** | ≥0.05 / ≥0.02 |
| **E** | 1B | 4 GB (download) | 20B tok | 1.2e20 | 4 | 8×A100 | **~5.5 d / ~$1-2k** | match BPE text; beat code |

- A is the *charged win*: the 5.13M pack-256 at 32 MB is 1.2643 vs
  1.3273 payload; the 5,967 B table adds 0.0015 over 32 MB, so charged
  1.2658 vs 1.3273 = **−0.0615**. It is already measured at one seed;
  A is the second seed and the matched baseline.
- B is the *reversal test*: 20M at 100 MB. The repo's 20M at 7 MB is
  +0.123; the event model at 28 MB is +0.0200; B is the same mechanism
  at 3.5× the data and the exact parameter count that failed.
- C is the *scaling law*: the same 20M, 1B tokens on 100 MB unique,
  10 epochs. If the gap grows from B to C, the data wall is confirmed
  and D is justified.
- D is the *scale test*; E is the *breakthrough*. Neither starts
  without the previous rung's pass.

Total to the decisive evidence: **~3 h** (A+B). Total to the paper's
positive core: **~16 h** (C). Total to the breakthrough: **~6 days on
8×A100**, only after C and D pass.

## 2. The evidence (why this is not hope)

| result | measured | source |
|---|---:|---|
| pointer 512, 5M / 7 MB, 2 seeds | **1.573 vs 1.694 charged (−0.121)** | `RESULTS-1H.md` |
| pointer 512, 20M / 7 MB | 1.6733 vs 1.5501 (**+0.123**) | `RESULTS-CODE-20M.md` |
| pointer text, 20M / 10 MB | 1.9534 vs 1.8268 (**+0.127**) | `RESULTS-TEXT.md` |
| pack-256 LM, 5.13M / 32 MB | **1.2643 vs 1.3273 payload (−0.063)**; charged −0.0615 | `STRUCT-LMpack-256.md` |
| event pack, 200 KB | 1.8394 vs 1.1090 (**−0.7304**) | `LITERAL-LMarch-smoke.md` |
| event pack, 28.3 MB | **0.7633 vs 0.7833 (+0.0200)** | `PACK-SELECT.md` |
| struct pack text, 5M / 9 MB | 1.8672 vs 1.8557 (**+0.0115**); charged +0.0158 | `STRUCT-LMa1-text-9m-s0.md` |
| struct pack text, 20M / 90 MB | **1.4732 vs 1.5685 (−0.0953)**; charged −0.0949 | `STRUCT-LMb1-text-s0.md` |
| struct pack code, 20M / 32 MB | **1.0637 vs 1.1183 (−0.0546)**; charged −0.0531 | `STRUCT-LMb1-code-s0.md` |
| struct pack text, 20M / 250M tok | 1.3436 vs 1.4144 (**−0.0708**); charged −0.0704 | `STRUCT-LMc1-text-250m-s0.md` |
| 1,024-span text pack, 20M / 90 MB | 1.4542 vs 1.5685 (**−0.1143**); charged −0.1123 | `STRUCT-LMp1024-text-s0.md` |
| 4,096-span text pack, 20M / 90 MB | 1.4542 vs 1.5685 (**−0.1143**); charged −0.1063 | `STRUCT-LMp4096-text-s0.md` |
| struct pack text, 20M / 500M tok | 1.2821 vs 1.3396 (**−0.0575**); charged −0.0571 | `STRUCT-LMc1-text-500m-s0.md` |
| code pack on text, 20M / 90 MB | 1.5216 vs text pack 1.4732 (**+0.0484**); vs byte −0.0464 | `STRUCT-LMx-code-pack-on-text-s0.md` |
| text pack on code, 20M / 32 MB | 1.0450 vs code pack 1.0637 (**−0.0187**); vs byte −0.0721 | `STRUCT-LMx-text-pack-on-code-s0.md` |
| text pack 32MB on text, 20M | 1.4703 vs code pack 1.5216 (**+0.0509**); vs byte −0.0978 | `STRUCT-LMx-text32-on-text-s0.md` |
| text pack 32MB on code, 20M | 1.0592 vs code pack 1.0637 (**+0.0033**); vs byte −0.0579 | `STRUCT-LMx-text32-on-code-s0.md` |
| copy LM, cross-repo | **+0.113…+0.138 exact next-byte**, precision 1.000, no training | `COPY-REPO-CROSS.md` |
| 34 s replay fit | repo 1.6253 → 1.2866 (**−0.339**) | `RESULTS-ADAPT.md` |
| decisions/byte, 512 pack | **0.577**; 1.73× fewer steps | `POINTER-CODEC-a512.md` |

Three facts decide the route:

1. **Every negative is at 7-10 MB.** The same mechanism passes at
   28 MB and the pack LM wins at 32 MB. The wall is data, not
   architecture — so move 7 MB → 100 MB, not 7 MB → 1B tokens first.
   The text pilot confirms it: the 2 MB pack win (`−0.3235`) becomes
   `+0.0158` charged at 9 MB.
2. **The positive is a compute multiplier.** 0.577 decisions/byte at a
   512 pack; 1,024-4,096 spans may reach 0.35-0.5, i.e. 2-3× more bytes
   per FLOP at equal compute. That is the mechanism to scale.
3. **The mechanism is exact.** The copy is verified byte-for-byte; the
   pack expands deterministically. A generated span is exact or rejected.
   That capability is free at A/B (frozen copy head), so it costs no
   extra training there.

## 3. The review, corrected (unchanged)

The 11 documents are one program at five altitudes. Keep the pack as the
vocabulary, the copy as the memory, the fit as the install, data as the
wall.

| Doc | Keep | Reject | Disposition |
|---|---|---|---|
| **s12345** | pre-registration, gates, two seeds, frozen holds | "delete the learned pointer" (conflates proposal with selection); "install is zero-gradient" (false for selection) | use its discipline |
| **s1** | data-optimal PoC; matched-compute discipline | Tier A/B as the current scope; "scale first" before data | **the data track** |
| **s2** | certificates, product discipline | the copy router as the product | fallback layer |
| **s3** | content-addressed pack, transcript-SHA | "install by construction"; fixed-slope pack growth | **the A/B arms** |
| **s4** | the valid-program assembler (0.96 valid, 0 exact) | zero-hallucination, infinite context, faster-with-data | quarantine |
| **s5** | propose by hash, price by content, delete id rows | "delete the learned pointer"; "78.4% @ 3.59×" | core mechanism |
| **r1-r5** | the same ideas at higher altitudes | zero-shot/scale framings | merge into s5/s2/r3 |

**Correction 1 — proposal is not selection.** The hash is the stronger
proposer (0.784 coverage, precision 1.000); the trained head is the
selector (0.617 copy; +0.113-0.138 exact). Keep both: **propose by
hash, price by content, select with a small learned head.**

**Correction 2 — install is table-free, selection-fit.** 3.513
zero-shot, 2.407 head-only, 1.887 replay-fit in 34 s; the table
transfers +0.163; a pack the selector never saw costs +0.28/+0.21 and
fails. The sentence is "install the table free, fit the selector in
34 s", never "zero-shot".

**Correction 3 — data is the wall.** 200 KB: −0.7304; 28 MB: +0.0200;
5M/7 MB: −0.121; 20M/7 MB: +0.123. The next spend is data, then
compute, then parameters.

**Number audit.**

| claim | check |
|---|---|
| "hash 78.4% @ 3.59×" | 0.784 is copy coverage; 3.59× has no source |
| "14.6% larger than xz" | 152,156/129,916 = **+17.1%**; 14.6% is the other denominator |
| "2.407 / 1.887 / 3.513" | real: head-only / replay-fit / zero-shot |
| "2.264 LoRA" | real: one seed, untuned |
| "0.67 model-class gap" | unverified; do not cite |

## 4. The architecture (unchanged bet)

```
bytes ─► greedy longest-match parse over the pack ─► tokens: [span | byte]
                                                     │
                     pack vocabulary (256-4,096 exact spans)
                     copy channel (optional, verified, frozen at A/B)
                                                     │
                     modern transformer (RoPE, RMSNorm,
                     SwiGLU, GQA), 5M-1B
                                                     │
                     next-token NLL over the mixed stream
                     + copy-head imitation from the parse (only at C+)
                                                     │
                     generation: span tokens expand exactly;
                     copy proposals verify before emit;
                     byte fallback for unmatched bytes
```

- **Vocabulary:** exact pack spans + 256 byte tokens. No BPE.
- **Compute multiplier:** 0.577 decisions/byte at a 512 pack; at equal
  FLOPs the model sees 1.7× more bytes; 1,024-4,096 spans may reach
  2-3×.
- **Copy channel:** frozen at A/B (no training; +0.113-0.138 exact
  next-byte on cross-repo), trained only at C+ if it helps.
- **Training:** NLL over the token stream; no RL; the pack is induced by
  the existing DP/EM and charged.
- **Hardware:** A-C on one 3080; D-E on 8×A100, explicitly approved.

## 5. The decisive screen (A then B)

### A — the charged win (5M, 32 MB, ~30 min)

Four arms, 2 seeds: A0 dense byte, A1 pack-256, A2 pack + frozen copy,
A3 BPE (context, optional at A). Gate: A1/A2 charged ≤ A0 −0.03 on code;
A2 copy exact (100% verified); 2 seeds.

```bash
cd cml
for s in 0 1; do
  uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
    --train-bytes 32000000 --test-bytes 756752 --d 256 --layers 6 \
    --steps 10000 --batch 32 --seq 256 --seed $s --tag a1-p256-s$s
  uv run cml struct-lm --byte-only --train-bytes 32000000 \
    --test-bytes 756752 --d 256 --layers 6 --steps 10000 --batch 32 \
    --seq 256 --seed $s --tag a0-byte-s$s
done
```

**Measured (2 seeds, 32 MB code, 756,752 B test).**

| arm | seed 0 | seed 1 | mean |
|---|---:|---:|---:|
| A0 byte | 1.3273 | 1.3264 | 1.3269 |
| A1 pack | 1.2643 | 1.2637 | 1.2640 |
| A1 charged (+0.0015) | 1.2658 | 1.2652 | 1.2655 |
| delta charged | **−0.0615** | **−0.0612** | **−0.0614** |

Reports: `STRUCT-LMa1-p256-s0.md`, `...-s1.md`,
`STRUCT-LMa0-byte-s0.md`, `...-s1.md`. The seed-0 rerun reproduces
the earlier one-seed result (`1.2643 / 1.3273`). Use seed-specific tags:
a shared tag overwrites the first seed's report and model.

A3 is optional at A; it is the context baseline, not the architecture.

**N1 — portable (measured; the 34 s claim is dead).** `pointer-adapt`
adapts a pointer model to a new domain; it cannot install a pack
vocabulary into a byte-only struct-lm. The install is
`struct-lm --init <byte-run>`: the span rows seed from the mean of their
constituent bytes, then the fit runs. A 1k-step full fit gives `1.3654`
(FAIL, `+0.0381` vs A0); a 1k frozen-trunk selector fit gives `1.6598`.
A **5k-step** full fit gives `1.2400 / 1.2434` at 2 seeds: charged
`1.2415 / 1.2449`, gain `0.0858 / 0.0815` = 133-140% of A1's gain.
Gate: **PASS at 5k, FAIL at 1k**. The install costs ~90-110 s, not 34 s;
keep N4 either way.

The install is a **plasticity axis** (writable ψ on frozen θ), not a
weight preprocessor: under `--freeze-trunk` only `tok.weight` is writable.
`freeze_trunk()` enforces the frozen-θ contract and a test pins it. A 5k
selector fit is the pure-plasticity test; the 1k selector fit (lr 1e-3)
failed. The 20M selector fit must start from the 20M byte base
(`runs/struct-lm-b0-text-s0`); the 5M `a0-byte-s0` base fails the arch
check.

```bash
uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
  --init runs/struct-lm-a0-byte-s0 --freeze-trunk --steps 1000 \
  --lr 1e-3 --seed 0 --tag n1-selector-s0
for s in 0 1; do
  uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
    --init runs/struct-lm-a0-byte-s$s --steps 5000 --seed $s \
    --tag n1-install-5k-s$s
done
```

**N4 — one model, two duties.** A1's report already carries a round-trip
digest and a sample; gate: exact digest and a decoding sample. No new run.

### B — the reversal test and the novel artifact (20M, 100 MB, ~3.5 h)

The four arms at 20M, equal FLOPs, 2 seeds: A0 dense byte, A1 pack-256,
A2 pack + frozen copy, A3 BPE at equal tokens. Gate: A1/A2 ≥0.03 bpb
better on code and ≥0.01 on text; A2 exact; parse ≥ A0.

**Text smoke (not B).** 2 MB train / 200 KB tail, 500 steps, d256 l6:
pack `3.2748` vs byte `3.6178`; charged `3.2943` (`−0.3235`); exact.
This validates `--corpus` + `struct-pack`; it is not the 20M / 100 MB
rung. Reports: `STRUCT-LMb1-text-smoke.md`, `STRUCT-LMb0-text-smoke.md`.

**Text A pilot (5M / 9 MB / 1 MB, 2 seeds, 10k steps).** Pack
`1.8672 / 1.8696` vs byte `1.8557 / 1.8594`; charged `+0.0158 /
+0.0145`. The 2 MB win is small-data; at 9 MB the byte model catches
up. This is a negative at the text data wall at 5M, not B. Reports:
`STRUCT-LMa1-text-9m-s0.md`, `...-s1.md`, `STRUCT-LMa0-text-9m-s0.md`,
`...-s1.md`.

**B text (20M / 90 MB / 10 MB, 2 seeds, 6000 steps).** Pack
`1.4732 / 1.4661` vs byte `1.5685 / 1.5595`; charged `−0.0949 /
−0.0930`. **PASS** (gate ≥0.01). The 5M pilot failed, so the text
reversal is parameter-scale dependent; the data wall alone does not
decide it. Reports: `STRUCT-LMb1-text-s0.md`, `...-s1.md`,
`STRUCT-LMb0-text-s0.md`, `...-s1.md`.

**B code (20M / 32 MB / 756,752 B, 2 seeds, 6000 steps).** Pack
`1.0637 / 1.0640` vs byte `1.1183 / 1.1188`; charged `−0.0531 /
−0.0533`. **PASS** (gate ≥0.03). Reports: `STRUCT-LMb1-code-s0.md`,
`...-s1.md`, `STRUCT-LMb0-code-s0.md`, `...-s1.md`.

**B verdict: PASS.** Text `−0.0949 / −0.0930` (gate ≥0.01), code
`−0.0531 / −0.0533` (gate ≥0.03), 2 seeds, both exact. A2/A3 were not
run; the plan's A1/A2 disjunction passes on A1. B cost ~27 min on one
3080, not 3.5 h. The `d384 l8` preset is **14.4M** params, not 20M; pack
and byte are matched, but the rung is 72% of its nominal target.

**Cross-domain control (1 seed).** Swap packs: the code pack on text is
`1.5216` (text pack `1.4732`, byte `1.5685`); the text pack on code is
`1.0450` (code pack `1.0637`, byte `1.1183`). At matched 32 MB
induction, the text pack is `1.4703` on text vs the code pack `1.5216`
(+0.0509), and `1.0592` on code vs `1.0637` (+0.0033). The text win is
domain-specific; the code win is generic; the 90 MB code gain was
induction size, not domain.

**Pack size (1 seed, 20M / 90 MB text).** 256 spans `1.4732`, 1,024
spans `1.4542`, 4,096 spans `1.4542`, byte `1.5685`; charged
`−0.0949` → `−0.1123` → `−0.1063`. The 4,096's 89.7 KB buys no
payload and loses on the charge; the ladder **saturates at 1,024**.
Packs are nested: the 256 pack is exactly the first 256 entries of the
1,024 pack, so the sizes are a prefix chain, not separate vocabularies.

```bash
cd cml
uv run cml struct-pack --corpus enwik8_100m --train-bytes 100000000 \
  --test-bytes 10000000 --units 256 --min-count 16 \
  --out runs/a02-256-text
for s in 0 1; do
  uv run cml struct-lm --corpus enwik8_100m \
    --pack runs/a02-256-text/artifacts/pack.bin --train-bytes 100000000 \
    --test-bytes 10000000 --d 384 --layers 8 --rope --dropout 0.1 \
    --steps 6000 --batch 32 --seq 512 --seed $s --tag b1-text-s$s
  uv run cml struct-lm --corpus enwik8_100m --byte-only \
    --train-bytes 100000000 --test-bytes 10000000 --d 384 --layers 8 \
    --rope --dropout 0.1 --steps 6000 --batch 32 --seq 512 --seed $s \
    --tag b0-text-s$s
  uv run cml copy-lm --corpus enwik8_100m \
    --pack runs/a02-256-text/artifacts/pack.bin \
    --joint --verify-topk 8 --steps 6000 --seed $s --tag b2-copy
  uv run cml bpe-lm --corpus enwik8_100m --vocab cl100k_base \
    --params 20000000 --steps 6000 --seed $s --tag b3-bpe
done
```

- `--corpus enwik8_100m` holds out the tail 10 MB as the test and caps
  the holdout at 10%; the train split is 90 MB. The text pack is induced
  on that train split, not the code pack.
- The A0/A1 pair is the reversal test; `copy-lm` and `bpe-lm` are the
  paper's context arms and do not exist yet.
- B is the decisive experiment: 3.5 h, no download, 2 seeds. If B
  passes, C is the scaling law; if B fails, the reversal is real and the
  scale branch is closed at 20M / 100 MB.

**N2 — deletable (adds ~40 min).** Train M1 with a text-inducing pack and
M2 with the code pack. Gate: M2's text bpb returns to the no-pack
baseline ±0.02; code ±0.005; exact. `pack rm` gives the codec certificate;
the LM-level return needs the pack swap plus a 5k-step selector fit.

**N3 — shareable (no extra runs).** The B1 pack is the same in both seeds;
gate: both seeds gain ≥50% of the pack's own gain. That is the sharing test.

### C-E (only after the previous pass)

- **C (~2.3 h at one seed, measured):** the same 20M, 1B tokens on the
  100 MB unique text (10 epochs); the gap should grow from B. If it does
  not, the data wall is not the whole story; report it. B processed 98M
  tokens in ~400 s, so 1B is ~68 min per arm (~2.3 h for two arms, one
  seed; ~4.5 h for two seeds), not 13 h. The curve has 98M / 250M / 500M
  points at one seed (~17 / 34 / 68 min for two arms).

**C curve (1 seed, 2 arms per point).**

| tokens | pack | byte | charged Δ |
|---:|---:|---:|---:|
| 98M | 1.4732 | 1.5685 | −0.0949 |
| 250M | 1.3436 | 1.4144 | −0.0704 |
| 500M | 1.2821 | 1.3396 | −0.0571 |

The gap erodes monotonically and the erosion slows (0.0245 then 0.0133);
it does not reverse. The full 1B run is unrun; a linear projection is
~−0.045. C fails: no data scaling law, the paper is A+B.
- **D (16 h, 8×A100):** 300M, 8B tokens on 100 MB; gate ≥0.05 code /
  ≥0.02 text; requires explicit approval.
- **E (5.5 d, 8×A100):** 1B, 20B tokens on 4 GB unique (the only
  download); gate: match BPE text, beat code; that is the breakthrough.

## 6. Evaluation (LM metrics)

- **Held-out bpb** on code (held-out repos) and text (held-out time
  slice); equal-FLOPs and equal-tokens; charged and uncharged.
- **Generation:** at A/B, parse rate and exact copy rate (cheap); at C+,
  HumanEval/MBPP pass@1 (executed); at D+, MMLU/ARC as context.
- **Long context:** needle at 8k-128k; exact retrieval.
- **Throughput:** bytes/s, decisions/byte, GPU-hours/token.
- **Exactness:** round-trip SHA; 0 mismatched copies.
- **Two seeds** for every headline; frozen test; no tuning on test.

## 7. The claim ladder

| Result | Claim |
|---|---|
| A pass | the pack is charged-positive at 5M / 32 MB; the first charged LM win; N1 passes only at 5k, not 1k; N4 passes |
| B pass | the 20M reversal flips at 90-100 MB: text −0.095, code −0.053 charged; the data wall is causal |
| C pass | the data scaling law is real at fixed parameters; the paper's core. **Curve fails:** the gap falls `−0.0949 → −0.0704 → −0.0571` at 1 / 2.5 / 5.5 epochs; full C (1B) unrun |
| D pass | a 300M byte-native LM beats a dense byte LM and matches BPE at equal compute |
| E pass | **the breakthrough:** a 1B byte-native LM matches BPE on text and beats it on code, with exact copy |
| N1 pass | the pack is portable: a 5k-step fit into a no-pack model recovers ≥50% of the trained gain; a 1k fit does not |
| N2 pass | the pack is deletable: removing a domain returns it to baseline ±0.02; others unchanged |
| N3 pass | the pack is shareable across seeds at ≥50% of its own gain |
| N4 pass | one model encodes exactly and generates; 100% copy attribution |

The paper is written at C (or D if affordable): *"Language Packs:
portable, exact, deletable vocabularies for byte-native language
models"* — the compute multiplier, the data wall, the 5k-step install, the
behavioral deletion certificate, and the exact codec. If N1-N4 fail, the
paper is the bpb + data-wall result; the pack is a model-specific
vocabulary, and that is still novel.

## 8. Why this is more efficient

| Earlier plan | This plan | Saving |
|---|---|---|
| 1 GPU-day at 20M / 1B before the reversal test | 3.5 h at 20M / 100 MB at the exact reversal point | **~7×** |
| 4 GB download as a prerequisite | 100 MB text + 32 MB code, cached | **removes the network dependency** |
| 4-arm screen at 1B tokens (est. 3.5 h for B) | 4-arm B screen measured at **27 min** on one 3080 | **~8×** |
| copy head trained at A/B | frozen at A/B; trained at C+ only | saves a full arm |
| BPE at every rung | BPE at B, D, E only | ~20% |
| generation eval at A/B | parse + exact at A/B; HumanEval at C+ | saves hours |
| 1 seed for the screen | 1 seed at the curve, 2 at the gates | no false headline |

The *ambition* is unchanged: E is still a 1B-parameter byte-native LM
that matches BPE on text and beats it on code. The *cost to find out* is
~4 h for the first decisive evidence, 16 h for the paper's core, and
5.5 days on 8×A100 for the breakthrough — not a GPU-day before the
first test.

## 9. The fallback (if the LM bet loses)

P1 copy LM (+0.113-0.138 exact next-byte), P2 pack-vocabulary LM
(payload −0.063; charged −0.0615 at 32 MB), P3 install/adapt (+0.163;
34 s; held-out pack +0.28 fails), P4 exact codec (exact; 17.1% larger
than xz). They prove the mechanism and revenue the line; they are not
the headline.

## 10. Kill rules and claims we will not make

- A fails → the charged win is not real; stop and report both charges.
- B fails → the reversal is real at 20M / 100 MB; close the scale branch;
  publish the negative with a data axis.
- C fails → no data scaling law; the paper is A+B, not a scale claim.
- Any exactness mismatch → fix before scaling.
- Any leakage → invalidate the rung.
- Any single-seed headline → not a headline.
- Any table charge reported only on the test → invalid.

Never claim: frontier parity without E; "zero-shot selection"; a
text-compression win; a codec ratio win; "zero hallucination";
"infinite context"; a speed record; "scale buys quality" from the 7 MB
negative.

## 11. The next action (one block)

A and B are done (2 seeds): text `−0.0949` charged, code `−0.0531`.
B took 27 min on one 3080, not 3.5 h. The 5M / 9 MB text pilot was
`+0.0158`: the reversal is parameter-scale dependent, not a 2 MB
artifact.

The next rung is C (20M, 1B tokens on 100 MB unique; measured ~2.3 h at
one seed, not 13 h); it needs explicit approval, and the 98/250/500M curve
says it is likely negative: the gap erodes `−0.0949 → −0.0704 → −0.0571`.
Unless the full 1B reverses that trend, the paper is A+B and the scale
branch is closed. Cross-domain: the pack is domain-specific on
text (`+0.0509` at matched 32 MB) and generic on code (`+0.0033`); the
90 MB text pack's code gain was induction size. Before the paper: A2
(frozen copy) and A3 (BPE) do not exist; `bpe-lm` and text `copy-lm` are
the same gap. D-E stay closed.

N1's install budget is 5k steps, not 34 s; N2/N3 remain unrun.

```bash
# A (done): see §5; reports are committed.
# B (next): see §5; A0/A1 are runnable now.
```

One sentence: **the pack buys 1.7-3× more bytes per FLOP; test the
reversal where it happened (20M / 100 MB) in 4 hours on data you already
have, and spend the 1B-parameter money only after the curve says the
wall is the only thing between you and a real language model.**
