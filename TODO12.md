# TODO12 — train the structure, not the bytes

Status: 2026-11-28. Supersedes `TODO11.md` as the working plan.
`TODO11.md` is the record of P2/T2/P1/T1e/RD1, the data-scale runs, and the
event-only resource path. `TODO9.md` is the research record.

## 0. Fresh context: start here

- `93 passed`; last code commit `cccd622`; this round adds context events,
  the charged-total gate, the val curve, seeding, and the pack-token
  generative LM.
- Run `cd cml && uv run pytest tests` before touching anything.
- Read, in order: `TODO11.md` §3, `cml/reports/
  LITERAL-LM-pack-events8m-5k.md`, `LITERAL-LMctx-events32m-20k-curve.md`,
  `LITERAL-LMconfirm-p256.md`, `PACK-SELECT.md`, `PACK-PROBE-full.md`,
  `TPACK-SCORE.md`, and `products/template-pack/README.md`.
- Do **not** rerun T1a-T1e or the 48 MB mixed model. Their rows are closed.
- **T3b passes the uncharged gate; the charged gate passes at 256 spans.**
  T3b0 smoke, T3b, T3b2 (curve + seeds) and T3d (32 MB) are done.
- Next: **T3h** — the bitstream format, the epoch-matched byte control,
  and a d640+drop 20k check. The generative architecture works and scales
  (`cml struct-lm`); exactness is an opt-in mode (0.155 exact at 1.2092),
  not the compression default.

Experiment discipline: after every code change, run the smoke in §7 before
any training claim. Change one variable per run, use the learning curve, and
do not launch blind sweeps or repeat a run without a new hypothesis.

The north star is close: total **0.9446** with the shipped 256-span pack and
its table charged once, against **1.004**; literal bytes are **0.785**, event
prediction **0.129**, table **0.031**. The one unmet clause is exactness:
**5.6%** fully exact lines against **15%**.

## 0b. The architecture — one model, four channels

1. **Structural pack** — shipped 256-span table (2,895 B compact), the
   first 256 entries of `a02-1024`; 0.031 bpb once on the test.
2. **Event LM** — causal transformer over pack ids. Its input history
   includes the already-decoded literal bytes, so the next span is
   conditioned on real code. Trained only on event positions. Saved to
   `runs/struct-<tag>/model.pt` with a `config.json` bound to the pack sha.
3. **Byte trunk** — frozen `-q2048`; codes literal bytes; never retrained.
4. **Exact-line channel** (optional) — template/fill pack. A line is fully
   exact when its fixed bytes and all fills are reconstructible without a
   literal byte.

Decode contract: the pack parse plus literal bytes reproduce the input. The
report records the SHA-256 digest, the pack sha, the model path, and the
config, so a decode is verifiable.

| mode | channels | charged bpb | exact lines |
|---|---|---:|---:|
| compression | 1+2+3 | **0.9446** | 0.056 |
| exact-lines | 1+2+3+4 | 1.2092 | **0.155** |

Exactness is a capability, not a term in the compression objective: the
template table costs 0.126 bpb and its decisions 0.135. Ship it opt-in.
See `EXACT-LINES.md`.

Still missing for the product: an arithmetic bitstream encoder/decoder that
consumes the saved event model and the frozen trunk. The current command
trains, reconstructs exactly, and writes the artifact; it does not yet emit
a `.cmlz` stream.

## 0c. Generative mode — the end-to-end LM

`cml struct-lm` trains a causal transformer on the **full parsed stream**
(pack spans + byte tokens) and samples. A span token expands to its bytes,
so generation decodes to text. Same data, steps, and params:

| recipe (48 MB) | params | val bits/byte | seconds |
|---|---:|---:|---:|
| byte control (32 MB) | 4.86M | 1.3273 | 228 |
| pack-256, d256×6, 10k | 4.93M | 1.2643 | 194 |
| pack-1024, d256×6, 10k | 5.13M | 1.2428 | 165 |
| pack-1024, d384×8, 10k | 14.8M | 1.1508 | 295 |
| pack-1024, d384×8, 20k + drop 0.1 | 14.8M | 1.0860 | 619 |
| pack-1024, d384×8, 20k + drop + **RoPE** | 14.8M | **1.0550** | 828 |
| pack-1024, d512×10, 10k | 32.3M | 1.1109 | 519 |
| pack-1024, d512×10, 20k + drop 0.1 | 32.3M | 1.0460 | 1,084 |
| **pack-1024, d512×10, 20k + drop + RoPE** | **32.2M** | **1.0411** | **1,253** |
| pack-1024, d640×12, 10k | 60.0M | 1.1058 | 1,010 |

The pack vocabulary beats the byte control at equal steps. **Capacity plus
regularization** is the recipe: d512 with 20k steps and dropout 0.1 reaches
1.0460. Width alone is not: d640/10k (1.1058) is worse than d512/20k+drop
at 2× the params. Dropout unlocks longer training: d384 10k 1.1508 → 20k+drop
1.0860. **RoPE beats learned positions** at the same recipe: d384 1.0860 →
1.0550 (−2.9%), and d512 1.0460 → **1.0411** (−0.5%). Under **matched
epochs** the pack vocabulary is +1.5% over a byte
control (pack 1.2428 / 3.3 epochs vs byte 1.2619 / 3.4 epochs), not the
5–7% seen at equal steps. Factor and modern heads are ~1–2% worse but ~40%
faster. Samples and caveats: `reports/STRUCT-LM.md`. Best artifact:
`runs/struct-lm-pack-1024-d512-48m-rope-drop20k/`.

## 1. Shipped — do not regress

| product | command | measured | tests |
|---|---|---|---|
| repo-memory | `cml repo` | 80 files, 9.84 MB → 476,080 B = **20.7x** | `test_repo_memory.py` |
| repo global | `cml repo --global` | 80 files → 390,024 B = **25.2x** | manual |
| checkpoints | `cml repo --global --checkpoint 32` | 20.4x, 41 snapshots, access ≤31 | `test_repo_memory.py` |
| memory-mcp | `cml mcp --index` | 5 exact tools + `repo://` resources | `test_mcp.py` |
| patch-guard | `cml patch` | exact apply or hard error | `test_tools.py` |
| repo-delta | `cml repo-delta` | 100/100 pairs exact, 8.3x | `REPO-DELTA.md` |
| log-delta | `cml logdelta` | 27.3x raw; gzip wins the fair baseline | `LOG-DELTA-REAL.md` |
| pack-doctor | `cml pack fit` | 1,024 → 498 paying spans, mean 12.9 B | `PACK-FIT.md` |
| verified copy | `cml copy-lm --verify-topk` | 38.6% at 100% exact, **1.56x** | `test_copylm.py` |
| template codec | `cml fill-copy` | exact; 0.122 B/B at 0.968 literals | `test_fillcopy.py` |
| Template Pack | `cml tpack` | 2,990 templates, 7,318 fills, 844 KB | `test_tpack.py` |
| pack MCP + diff | `cml tpack --diff`; `cml mcp --pack` | exact diff; `template://` + `pack_search` | `test_tpack.py`, `test_mcp.py` |
| install transfer | `cml tpack --score` | +0.163 literal bpb; net -0.038 | `TPACK-SCORE.md` |
| pack probe | `cml memory-probe --pack` | 0.804 total bpb with free ids | `PACK-PROBE-full.md` |
| **context events** | `cml literal-lm --events-only --event-context` | **0.9446 charged, exact round-trip** | `test_literallm.py` |

## 2. What the research established

- Exact copying is a **data-structure** problem; the hash dominates learned
  pointers. The pack is the structural memory, not a compressor.
- The structural interface reaches **same-size parity** when data grows:
  2 MB mixed 3.712 / byte 3.369 (gap 0.343); 8 MB mixed 1.661 / byte
  1.639 (gap 0.022).
- Ten thousand steps at 2 MB overfit both arms (6.680 / 6.621); more steps
  on fixed data are not a budget test.
- The north star must compare to the `-q2048` trunk: 1.109 on the 100 KB
  codebench slice, 0.974 on the 756 KB pack-probe slice.
- **Event-only prediction was the defect, not the budget.** The old stream
  dropped the literal bytes (31.4% of the test) that determine the next pack
  span. Conditioning the event model on the decoded literal bytes cut the
  event term 1.0272 → 0.5744 at 8 MB/5k and → 0.4221 at 32 MB/20k.
- **Pack size must be chosen with the table charged.** The 1,024-span pack
  costs 11,333 B = 0.1198 bpb once and needs event ≤0.361; it reaches 0.457
  at 32 MB/10k. The 256-span prefix costs 2,895 B = 0.0306 bpb and is the
  optimum: event 0.1290, literal 0.7850, charged total **0.9446**.
- **Pack size selected on held-out files, not the test.** Hold out every
  7th file of the 32 MB prefix (284 files / 4.4 MB) and train on the other
  1,703 files / 28.3 MB. Charged validation: 128 spans 0.7785, **256
  0.7633**, 512 0.7954, 1,024 0.8577. The ranking matches the earlier
  test bracket; 1,024 misses even +0.03 on validation. One test
  confirmation with 256 spans: **0.9446** charged, round-trip OK.
- Matched 32 MB/10k, d192×4, event-context on the test: 128 spans 0.9675,
  256 spans **0.9446**, 512 spans 0.9932, 1,024 spans 1.0999. Seeded
  256-span runs: 0.9446 (seed 0) / 0.9437 (seed 1). Unseeded run-to-run
  spread was 0.0027, so the seed call was added to `run()`.
- The 20k curve (32 MB, 1,024 spans) is still falling on validation:
  0.4492 / 0.3880 / 0.3688 / 0.3582 at 4k/8k/12k/16k. Test event at 20k is
  0.4221. The smaller pack wins without more steps.
- **Fully exact lines are a different mechanism.** The span pack reaches
  8.8% at 1,024 spans and 5.6% at 256. Adding up to 512 frequent whole lines
  raises it only to 8.9% for +0.134 bpb. The 15% clause belongs to the
  template/fill surface (`codebench` 17.6%), not the span parse.
- The 48 MB mixed-vocab path remains closed: it needs ~24k steps and OOMs at
  batch 32.

## 3. Plan (ordered)

0. **North star — byte code LM with exact structural memory.** Target:
   total ≤**1.004 bpb** on the 756 KB test (trunk 0.974 + 0.03), table
   charged once, exact round-trip, ≥15% fully exact lines.
   - Current: **0.9446 charged** (event 0.1290 + literal 0.7850 + table
     0.0306), coverage 0.410, round-trip OK, exact lines 5.6%. Total PASS;
     exactness MISS.
0. **T3b0 — smoke** (≤1 min, every code change). **Done.**
   - 200 KB/100 KB, d64×1, 10 steps, `--event-context`; asserts parse,
     report, round-trip field, frozen-trunk load. No bpb claim.
1. **T3b — event-model scale. Done.**
   - 32 MB train, 10k steps, d192×4, event context, 1,024 spans.
   - Uncharged total **0.9801** (event 0.4573); charged 1.0999 → MISS.
     The 1,024-span pack cannot pass once its table is charged.
2. **T3b2 — curve and targeted hyperparameters. Done.**
   - 8 MB: 5k 0.5744, 10k 0.5368. 32 MB: 5k 0.5521, 10k 0.4573, 20k
     0.4221. seq 512 at 5k: 0.5702 (no gain). d384×8 at 5k: 0.6505 (overfit).
     Validated 20k curve still falling; seeds stable.
3. **T3d — event data scale. Done for 32 MB.**
   - 16/32 MB; 32 MB is the current training set. 48 MB costs ~1.5x parse
     and may still help, but the 256-span pack already clears the total.
4. **P1b — pack table charged. Done; adopt 256 spans.**
   - Metric now reports `charged_bpb = total + 8*len(lex.blob())/n`.
   - Selected on held-out files (284 files / 4.4 MB), not the test:
     256 spans wins at 0.7633 charged; 1,024 misses. One test confirmation:
     0.9446. See `PACK-SELECT.md`.
   - Keep `pack fit` (498 paying spans) as a product; the 256-span prefix
     is the north-star pack.
5. **T3g — line-exactness. Measured; keep as a mode.**
   - K=512 templates: 0.155 exact, 11,950 B table, 1.152 flat standalone.
   - Union with the span codec: **1.2092** (span 0.948 + template 0.261).
   - The span path alone: **0.9446** at 0.056 exact. The goals trade; do not
     merge the tables by default. See `EXACT-LINES.md`.
   - Product decision: compression mode stays the default; exact-line mode is
     opt-in for callers that need line recall.
6. **T3h — generative stream. Recipe found; bitstream next.**
   - `cml struct-lm` trains and samples end-to-end. Best:
     d512×10, 48 MB, 20k, dropout 0.1 + RoPE → **1.0411**.
   - Dropout unlocks longer training: d384 10k 1.1508 → 20k+drop 1.0860.
     RoPE adds −2.9% at d384, −0.5% at d512. Width alone loses:
     d640/10k 1.1058.
   - Artifacts: `runs/struct-lm-<tag>/` (model, config, sample).
   - Remaining: arithmetic encode/decode, the epoch-matched byte control,
     and a d640+drop 20k check.
7. **T3c — factorized event output.** Only if T3g needs event headroom.
   - Template/cluster first, fill suffix second; or a hierarchical 1,024-way
     code. Gate: charged total ≤1.004 at equal steps.
7. **T3e — context-aware events. Done** (this round's main result).
   - Literal bytes are decoded by the frozen trunk before the next event, so
     they are free context. Do not regress to event-only streams.
8. **T3f — model scale.** Deferred; d384×8 overfits 32 MB. Only after data
   or T3g changes the budget.
9. **PG1/RD1b** — patch-guard breadth and cross-project install. Product
   hardening, not the blocker.

## 4. Queue

| id | hypothesis | command | pass signal | cost |
|---|---|---|---|---|
| **T3b0** | smoke after every change | 200 KB/100 KB, d64×1, `--event-context` | parse + report + round-trip | 1 min |
| **~~T3b~~** | ~~event model scales~~ | done: 1,024 spans uncharged | 0.9801 total; charged miss | done |
| **~~T3b2~~** | ~~curve, one variable~~ | done: 10k/20k, seq, d384, seeds | charged pass at 256 spans | done |
| **~~T3d~~** | ~~event data scale~~ | done: 32 MB | 0.4221 event | done |
| **~~T3e~~** | ~~context-aware events~~ | done: literal bytes as context | event 1.027 → 0.129 | done |
| **~~P1b~~** | ~~pack table charged~~ | done: file-level selection picks 256 | 0.9446 test, 0.7633 val | done |
| **~~T3g~~** | ~~template lines + spans~~ | done: exactness is a mode | 0.155 at 1.2092 | done |
| **T3h** | bitstream + matched control | `cml struct-lm`; `cml codec` | digest match; fair power claim | 1-2 days |
| **~~T3g-gen~~** | ~~generative pack LM~~ | done: `cml struct-lm` | 3 variants train + sample | done |
| **T3c** | factorized event output | cluster → suffix head | charged total ≤1.004 | 1 h |
| **T3f** | model scale | d384×8 after T3g | charged total ≤1.004 | GPU-day |
| **PG1** | patch-guard breadth | `cml patch --base --diff` | exact or refusal | 1 CPU-day |
| **RD1b** | cross-project install | `cml tpack --score --pack a --repo b` | ≥0.15 bpb, exact | 1 day |

## 5. What not to do

- No event-only stream. Literal bytes are free context after trunk decode;
  dropping them was the T3b defect.
- No pack-size claim without `charged_bpb`. A 1,024-span pack is 0.12 bpb of
  table on a 756 KB slice and turns the gate into a miss.
- No 48 MB mixed-vocab run; it needs ~24k steps and OOMs at batch 32.
- No more full-vocab byte training; the frozen `-q2048` trunk is the byte
  fallback.
- No vocabulary caps or per-type dual heads as the main path; they were
  screened at one budget, which does not close a mechanism.
- No new base training; use the frozen trunk.
- No claim without an exact round-trip, a digest, or the pack table charged.
- Do not condemn event prediction from one miss. Check the learning curve,
  hyperparameters, and defects before changing the mechanism.

## 6. Definition of done

The architecture is done when one command:

1. loads the shipped pack and the frozen trunk,
2. trains or loads the event LM bound to the pack sha,
3. emits a self-contained bitstream that decodes to the input with a digest,
4. charges the pack table once and reports size.

Status: 1-2 and exact reconstruction + digest are done (**0.9446 charged**,
round-trip OK, digest `05dc8225931ea33b`, `runs/struct-arch-p256/`). Step 3 (bitstream) is the remaining
engineering. Exact lines are an opt-in mode (0.155 at 1.2092), not the
default path. Every code change gets the smoke first.

## 7. Commands

```bash
cd cml
uv run pytest tests
uv run cml codebench --repo /home/me/hncm/cml --max-bytes 2000000
uv run cml tpack --repo /home/me/hncm/cml --out /tmp/cml.tpack --search "def "
uv run cml tpack --diff /tmp/a.tpack /tmp/b.tpack
uv run cml tpack --score --pack /tmp/a.tpack --repo /home/me/hncm/cml
uv run cml pack fit runs/a02-1024/artifacts/pack.bin --out /tmp/pack-fit.bin
uv run cml memory-probe --pack runs/a02-1024/artifacts/pack.bin \
  --bytes 756752 --copy-bpb 0.974
# smoke: run after every code change
uv run cml literal-lm --events-only --event-context \
  --pack runs/a02-256/artifacts/pack.bin \
  --d 64 --layers 1 --heads 4 --steps 10 --batch 4 --seq 64 \
  --train-bytes 200000 --test-bytes 100000 --tag=events-smoke
# north-star gate: charged table, 256 spans, 32 MB, 10k steps
uv run cml literal-lm --events-only --event-context \
  --pack runs/a02-256/artifacts/pack.bin \
  --d 192 --layers 4 --heads 4 --steps 10000 --batch 32 --seq 256 \
  --train-bytes 32000000 --test-bytes 756752 --tag=ctx32m-p256-s0
# learning curve (5% val split, 95% train)
uv run cml literal-lm --events-only --event-context --curve \
  --pack runs/a02-1024/artifacts/pack.bin \
  --d 192 --layers 4 --heads 4 --steps 20000 \
  --train-bytes 32000000 --test-bytes 756752 --tag=ctx32m-20k-curve
uv run cml struct-lm --pack runs/a02-256/artifacts/pack.bin \
  --d 256 --layers 6 --heads 8 --steps 10000 --tag=pack-256
uv run cml struct-lm --pack runs/a02-1024/artifacts/pack.bin \
  --d 512 --layers 10 --heads 8 --steps 20000 --dropout 0.1 --rope \
  --train-bytes 48000000 --tag=pack-1024-d512-48m-rope-drop20k
uv run cml struct-lm --byte-only --d 256 --layers 6 --heads 8 \
  --steps 10000 --tag=bytes
uv run cml repo-delta --repo R --sample 100 --seed 0
uv run cml patch --base B --diff D --expect E
```

## References

- `TODO11.md`: P2/T2/P1/T1e/RD1, data scale, event-only resource path.
- `TODO10.md`: previous plan and the B1/T0-T1d/TP1 record.
- `TODO9.md` §15-16: copy-head and template-fill research.
- `cml/reports/TEMPLATES.md`, `EVENT-LM.md`, `FILL-COPY.md`,
  `LITERAL-LM.md`, `LITERAL-LMctx-events32m-20k-curve.md`,
  `LITERAL-LMctx32m-p256-s0.md`,
  `LITERAL-LM-pack-events8m-5k.md`, `TPACK.md`, `TPACK-SCORE.md`,
  `PACK-PROBE-*.md`, `PACK-FIT.md`, `REPO-DELTA.md`.
- `products/template-pack/README.md`: product surface and limits.
