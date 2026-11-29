# TODO12 — train the structure, not the bytes

Status: 2026-11-29. The record; superseded by `TODO13.md` as the working
plan. This file records T1-T10, the copy LM, the concept codec, and the
SFT/DPO pilot. `TODO11.md` is the record of P2/T2/P1/T1e/RD1, the
data-scale runs, and the event-only resource path. `TODO9.md` is the
research record.

## 0. Fresh context: start here

- `108 passed`; this file is the record. Read `TODO13.md` for the
  working plan and the remaining work.
- The repo-grounded copy accuracy test is the head of this change.
- Run `cd cml && uv run pytest tests` before touching anything.
- Read, in order: `cml/reports/LEDGER.md` (charged product ledger),
  `CMLZ.md` (the bitstream result), `STRUCT-LM.md`, `EXACT-LINES.md`,
  `PACK-SELECT.md`, `PACK-PROBE-full.md`, and
  `products/template-pack/README.md`.
- Do **not** rerun T1a-T1e, the 48 MB mixed-vocab model, or the closed
  sweeps in §2. Their rows are closed.
- **Two modes of one architecture now emit a `.cmlz` stream:**
  - **Generative product** (`cml struct-lm`): pack-token LM that trains
    and samples.  Best **1.0411 bits/B**.  The bitstream payload on the
    64 KiB slice is 1.2217 vs the model's 1.2157; the full-test payload
    is **~1.047**.
  - **Compression ablation** (`cml literal-lm --events-only
    --event-context`): event LM + frozen trunk + charged pack table.
    The old **0.9446** is dead: it omits the parse segmentation.  The
    real charged bitstream is **1.3801** at 256 spans (1.1752 at 128).
- **T3i settled: the compression size claim is retired.** The best ideal
  parse model over `(previous gap, previous span)` charges 3.386 bits/span at
  128 spans = 0.1205 bpb, so its floor is **1.0880**; order-0 is 1.1735.
  Both lose to the frozen trunk 0.9739 and to the struct stream ~1.05.
  Even a free parse gives only 0.9675.  `literal-lm` is now the ablation;
  `struct-lm` is the compression product.  See `CMLZ.md` §T3i.
- **T3h2 closed by budget.** The d384 dropout bracket is 1.0847 / 1.0860
  / 1.0949 (0.05 / 0.10 / 0.15): a tie and a loss.  d640×12 was killed
  at 11 min.  Cost ≈2,000 s, best number unchanged.  No more 20k runs.
- **T4 done: `LEDGER.md`.** Real wins are repo memory (40x), repo delta
  (8.3x), the frozen trunk (0.974), and the fast pack as a **speed** mode
  (0.804 vs 1.265).  Struct/event/template arms are capabilities; the
  template pack breaks even only at **178 MB**.
- **T1a done: the trunk is code-only.** 16 KiB: code 1.238, prose 3.224,
  JSON 2.835, TOML 2.809, log 2.536.  Chunk 2,048 is best (1,024 +0.06;
  512 +0.16; 256 +0.30).  No cheap random-access win.
- **T1b done: CMLP portfolio.** `cml cmlp` prices the struct stream and
  gzip, stores the smaller, adds 10 B.  4 KiB code: **1,109 B vs gzip
  1,508**; 16 KiB code: **3,275 vs 4,582**; 4 KiB prose: gzip wins.
  The code arm is exact; see `CMLP.md`.  This is a side product, not the
  north star.
- **NORTH STAR: copy-or-generate LM with exact memory.**
  - 2 MB memory pack, 100 KB held-out code: the copy covers **78.4%** of
    bytes at **100% precision**; the trunk's top-1 is 77.8% and the
    copy-or-generate model reaches **90.9%** exact/byte.  **+13.1 points**;
    **58.9% of the trunk's errors removed**.  Zero training:
    `cml copy-lm --accuracy`.
  - The base trunk generates; the memory copies exact spans; the copy is
    verified; the fallback is the trunk.  This is the capability, not a
    bpb claim.
  - **T6: the repo memory is the stronger source.** A 90 MB pack from
    five git histories (1,823 versions) covers **99.3%** of the held-out
    `fastapi/routing.py` when its earlier versions stay in the pack, and
    **87.1%** when its whole history is removed; precision is 1.000 in
    both.  Combined exactness is **0.997 / 0.942** vs the trunk 0.819.
    Both rows beat the 2 MB pack 0.784.  See `COPY-REPO.md`.
  - **T6b: it generalizes across projects.** The same 90 MB pack covers
    **0.835** of `flask/app.py` and **0.892 / 0.888** of `httpx`
    `_models.py` / `_client.py` at 100% precision, lifting the trunk to
    **0.925 / 0.957 / 0.953** combined.  The memory is a code memory,
    not a repo-specific overfit.  See `COPY-REPO-CROSS.md`.
  - **T8: the copy memory is the arity-0 concept memory.** The template
    channel (`templates.py`, `tpack.py`) is the arity-n concept memory:
    exact fixed bytes plus typed holes. On a 19/5 file holdout of this
    repo, templates cover **0.713** of held-out bytes; **0.445** are
    known templates with *new* fill combinations. The flat copy covers
    0.877; the union is **0.954**. The concept channel adds **+0.077**
    exact coverage. See `CONCEPT-UNION.md`.
  - **T10: the complete policy is 2.63 B/decision.** Zero-training:
    fixed 0.342, lexicon fills 0.283, memory fills 0.030, literals
    0.345; **0.380 decisions/B**; layout coverage 1.000 by construction.
    The SFT target is the 0.345 literal fills; the memory pointer is a
    small 0.030 at this scale. See `CONCEPT-POLICY.md`.
  - **PRODUCT: `cml concept-codec`.** Fit a template pack on a repo,
    then encode/decode any file exactly with templates + fills + memory +
    literals. A 30 KB held-out file: 0.690 B/B frame, 21.31 B/decision, table
    125 KB charged once; exact. Not a ratio win below the break-even.
    See `CONCEPT-CODEC.md`.
  - **DPO pilot: aggressive collapses, conservative ties.** SFT is
    0.117-0.129 fill accuracy and 4-6% on new combinations. DPO at 100
    steps, lr 1e-5, beta 0.1 collapses to 0.058 / 0.9%; at 20 steps,
    lr 1e-6, beta 0.02 it ties 0.117 / 4.2%. DPO cannot create a
    capability SFT lacks; the next lever is the long-fill copy pointer,
    not a larger fill softmax.
  - **Copy-pointer diagnostic: the ceiling is 0.751.** 75.1% of held-out
    fills appear earlier in the context; a trivial recent-same-kind
    pointer gets 0.099; SFT gets 0.127. Selection, not vocabulary, is
    the gap. The next lever is a learned pointer over the context, not
    DPO.
- **T4b done: the template table does not pay locally.** The largest local
  code corpus is 90 MB; the 844 KB table is 0.075 bpb there, still above
  the 0.038 gain.  No local corpus crosses 178 MB.  The template channel
  stays exact-only.
- **CMLP speed-size:** pack 256 is 1,187 B / 2.318 bpb / 8.0 s / 4.9M;
  pack 1,024 is 1,099 B / 2.146 bpb / 13.0 s / 32.2M.  The 1,024 is the
  ratio default; the 256 is the fast arm.
- **T6 done: repo-grounded copy.** The 90 MB repo memory is the stronger
  copy source: 0.993 coverage on a held-out version, 0.871 across files,
  both at 100% precision.  `cml copy-lm --accuracy --pack-history ...
  --holdout ...`; see `COPY-REPO.md`.  The product is the repo-grounded
  copy-or-generate LM; the repo memory/MCP is the source.
- **T8 done: the concept memory is complementary.** The pack is the
  arity-0 concept memory; templates with typed holes are the arity-n
  fragment.  The union covers 0.954 vs 0.877 for the flat copy; see
  `CONCEPT-UNION.md`.
- **T10 done: the complete policy is 2.63 B/decision.** Fixed 0.342,
  lexicon fills 0.283, memory fills 0.030, literals 0.345; 0.380
  decisions/B; layout coverage 1.000 by construction.  See
  `CONCEPT-POLICY.md`.
- **T5 (remainder) — product hardening, CPU-only.** Repo memory/delta,
  CMLP fast arm, patch-guard breadth, cross-project install, MCP.  New
  compute is capped by §0e: T0 CPU default, T1 ≤2 min inference on
  request, T2 ≤5 min inference by exception, no training runs.  After
  that, T7 (copy gate) and T9 (SFT + DPO concept policy) need the paid
  budget.

Experiment discipline: after every code change, run the smoke in §6 before
any training claim. Change one variable per run, use the learning curve, and
do not launch blind sweeps or repeat a run without a new hypothesis.

## 0b. The architecture

Four channels, two modes.

1. **Structural pack** — 1,024 spans (`a02-1024`, 11,333 B) or its 256-span
   prefix (2,895 B). Compact table, charged once on the evaluated bytes.
2. **Structural LM** — causal transformer over pack ids. In compression mode
   the input history includes the already-decoded literal bytes, so the next
   span is conditioned on real code. In generative mode it predicts spans and
   bytes on one flat vocabulary.
3. **Byte trunk** — frozen `-q2048`; codes literal bytes; never retrained.
4. **Exact-line channel** (opt-in) — template/fill pack. A line is fully
   exact when its fixed bytes and all fills are reconstructible without a
   literal byte.

Decode contract: the pack parse plus literal bytes reproduce the input. The
compression report records the SHA-256 digest, the pack sha, the model path,
and a `config.json`, so a decode is verifiable.

| mode | command | channels | charged bpb | exact lines |
|---|---|---|---:|---:|
| compression (ablation) | `literal-lm --event-context` | 1+2+3, **no parse** | 0.9446 lower bound | 0.056 |
| compression (codec) | same + gap channel | 1+2+3+parse | **1.3801** @256; 1.0880 ideal floor | 0.056 |
| exact-lines | (opt-in) | 1+2+3+4 | 1.2092 | **0.155** |
| generative (codec) | `struct-lm` | 1+2 (no frozen trunk) | **~1.047** payload | n/a |

Exactness is a capability, not a term in the compression objective: the
template table costs 0.126 bpb and its decisions 0.135. Ship it opt-in.
See `EXACT-LINES.md`.

## 0c. Results

### Compression mode (756,752 B test, table charged)

| span pack | event bpb | literal bpb | table | charged | note |
|---:|---:|---:|---:|---:|---|
| 128 | 0.0397 | 0.9119 | 0.0159 | 0.9675 | under-covered |
| **256** | **0.1290** | **0.7850** | **0.0306** | **0.9446** | **chosen** |
| 512 | 0.2928 | 0.6420 | 0.0585 | 0.9932 | |
| 1,024 | 0.4573 | 0.5227 | 0.1198 | 1.0999 | table too costly |

Selected on held-out files, not the test (`PACK-SELECT.md`): 256 spans wins
at 0.7633 charged; 1,024 misses even +0.03. Seeds 0/1: 0.9446 / 0.9437.
Artifact `runs/struct-arch-p256/`, digest `05dc8225931ea33b`.

**These charges exclude the parse channel.** Once segmentation is carried,
128 spans is the cheapest real stream: 1.0880 with an ideal order-1 parse
model, 1.1752 with the shipped order-0 gap coder. 256 spans is 1.3076 /
1.3801. The table ranking above is a model-cost ranking, not a codec ranking
(`CMLZ.md` §T3i).

### Generative mode (48 MB train, pack-1,024, 10k steps unless noted)

| recipe | params | val bits/byte | seconds |
|---|---:|---:|---:|
| byte control (32 MB) | 4.86M | 1.3273 | 228 |
| byte control, 48 MB, 20k | 4.86M | 1.2619 | 339 |
| pack-256, d256×6 | 4.93M | 1.2643 | 194 |
| pack-1024, d256×6 | 5.13M | 1.2428 | 165 |
| pack-1024, d384×8 | 14.8M | 1.1508 | 295 |
| pack-1024, d384×8, 20k + drop 0.1 | 14.8M | 1.0860 | 619 |
| pack-1024, d384×8, 20k + drop + RoPE | 14.8M | 1.0550 | 828 |
| pack-1024, d512×10 | 32.3M | 1.1109 | 519 |
| pack-1024, d512×10, 20k + drop 0.1 | 32.3M | 1.0460 | 1,084 |
| **pack-1024, d512×10, 20k + drop + RoPE** | **32.2M** | **1.0411** | **1,253** |
| pack-1024, d640×12 | 60.0M | 1.1058 | 1,010 |

**Capacity plus regularization is the recipe.** Dropout unlocks longer
training (d384 1.1508 → 1.0860); RoPE beats learned positions (d384 −2.9%,
d512 −0.5%); width alone loses (d640/10k is worse than d512/20k+drop at 2×
params). Under **matched epochs** the pack vocabulary is only **+1.5%** over
the byte control (1.2428 vs 1.2619), not the 5–7% at equal steps. Best
artifact `runs/struct-lm-pack-1024-d512-48m-rope-drop20k/`.

### Bitstream (64 KiB prefix of the test, exact round-trip)

| mode | payload bpb | model claim | header | stream bpb |
|---|---:|---:|---:|---:|
| struct (d512+drop+RoPE) | **1.2217** | 1.2157 | 574 B | 1.2917 |
| events (p256 + trunk) | **1.5297** | n/a (1.3495 charged full) | 710 B | 1.6163 |

On the full test the struct model is 1.0411, so the payload is ~1.047.  The
events full-test components are event 0.1290 + literal 0.7850 + **gap
0.4355** = 1.3495, table 0.0306, charged **1.3801**.  The 64 KiB slice is
harder (literal 0.9465), not a model regression.  See `CMLZ.md`.

### Dropout bracket (d384×8, 48 MB, 20k, one seed)

| dropout | val bits/B | seconds |
|---:|---:|---:|
| 0.05 | 1.0847 | 704 |
| **0.10** | **1.0860** | 619 |
| 0.15 | 1.0949 | 626 |

0.05 and 0.10 are a tie (Δ0.0013, below seed noise); 0.15 is worse
(+0.0089).  The bracket cost **1,330 s** and found no win.  0.10 stays.

### Components screened

| variant | flag | verdict |
|---|---|---|
| factorized span-vs-byte head | `--factor` | −1.2% quality, ~40% faster |
| RMSNorm + SwiGLU | `--modern` | −1.0% quality, ~40% faster |
| residual dropout | `--dropout p` | **+5.8%**, unlocks 20k steps |
| dropout bracket | `--dropout 0.05/0.15` | tie / worse; 0.10 stays |
| rotary positions | `--rope` | **+2.9%** at d384, +0.5% at d512 |
| seq 512 at half updates | `--seq 512` | −3.2%, confounded |

## 0d. Defects found and fixed — do not reintroduce

1. **Event stream dropped literal bytes.** 31.4% of the test was invisible
   to the event model. Fixed by interleaving decoded bytes as context:
   event 1.0272 → 0.1290.
2. **Pack table was uncharged.** A 1,024-span pack looked like a pass but
   costs 0.12 bpb. Fixed: `charged_bpb` in every report.
3. **Pack size chosen on the test set.** Fixed by file-level holdout
   (`PACK-SELECT.md`).
4. **`--seed` was ignored.** Fixed: `torch.manual_seed(seed)` in `run()`.
   The flag now changes the result (0.9446 / 0.9437).
5. **`self.type` as an attribute name** shadows `nn.Module.type`; the heads
   are `kind` / `span_head` / `byte_head`. Do not rename them back.
6. **The parse channel was uncharged.** The compression sum assumes the
   decoder knows where every span starts. A self-contained stream must
   carry that segmentation. The adaptive gap model costs **0.4355 bpb** at
   256 spans (0.2077 at 128), so the real charged stream is **1.3801**, not
   0.9446. This is a finding, not a fix: the old number is a lower bound.
   Do not quote 0.9446 as a codec.

## 0e. Resource budget — the new constraint

The last recipe checks cost **≈2,000 s** of GPU time and did not move the
best number (1.0411); the d384 dropout bracket moved by **0.0013**, below
seed noise.  The compression claim is retired, the product bitstream is
done, and the remaining training branches are flat.  Treat compute as the
scarce resource.

| tier | budget | allowed | default |
|---|---|---|---|
| **T0** | CPU only | evaluate existing artifacts, reports, codecs, products | **yes** |
| **T1** | ≤ 2 min GPU | inference, 4 KiB codec proof, one forward check | on request |
| **T2** | ≤ 5 min GPU | inference only, one pre-registered question | exception only |
| banned | — | training runs, 20k steps, 48 MB, 32M+, sweeps | no |

Every future experiment must state: the hypothesis, the one changed
variable, the stop rule, and the expected information gain.  If the
expected gain is below seed noise (≈0.005 bits/B), do not run it.  If the
answer already exists in `runs/` or `reports/`, read it instead.

**Strategic consequence.**  The neural branch is frozen as a research
artifact.  The product is the zero-training surface: the frozen `-q2048`
trunk (0.974), repo memory/delta, exact fill-copy, tpack, patch guard,
MCP, CMLP, and the `struct-lm` bitstream for existing artifacts.  No
training runs at all; T2 is inference only and needs a paid product gate.

## 0f. Product ledger

`LEDGER.md` is the zero-GPU consolidation.  Charge every table and parse,
and the rank changes:

| real wins | table | size | baseline |
|---|---|---:|---:|
| repo memory | first version | **40.0x** | gzip 6.1x |
| repo delta | none | **8.3x** | — |
| frozen trunk | none | **0.974 bpb** | 1.265 control |
| fast pack | 11,333 B | **0.804 bpb**, 3.19x faster | 1.265 control |
| copy-lm | pack | **1.56x** | — |
| **CMLP** | installed | **min(struct, gzip) + 10 B** | gzip |

Trunk domain (16 KiB): code **1.238**, shakespeare 3.224, JSON 2.835,
TOML 2.809, log 2.536.  It is a code model.  CMLP stores struct for
code (4 KiB **1,109 B vs gzip 1,508**) and gzip off-domain.

| exactness / research | charged size | note |
|---|---:|---|
| struct bitstream | **1.17 bpb** | 1.047 payload; exact |
| event bitstream | **1.3801 bpb** | parse charged |
| exact lines | **1.2092 bpb** | 15.5% exact |
| template install | 1.116 on 79.5 KB | **break-even 178 MB** |

The only products that survive on small inputs are the ones with no learned
table: repo memory, repo delta, and the trunk.  The structural bitstreams
are capabilities, not ratio wins.  The fast pack is a speed mode, not a
ratio mode.

## 0g. The north star: copy-or-generate

The product is not a compressor.  It is a **language model with exact
structural memory**:

1. the base trunk generates the next byte;
2. the memory proposes an exact prior span;
3. verification accepts the copy or falls back to generation;
4. the copy is exact by construction; the fallback is the model.

The first measurement is positive:

| memory | held-out | copy coverage | precision | trunk exact | combined | benefit | error recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 MB pack | 100 KB | **0.784** | **1.000** | 0.778 | **0.909** | **+0.131** | **0.589** |

The zero-training copy covers 78.4% of held-out bytes exactly and cuts the
trunk's next-byte errors by **58.9%**.  The trunk is already right on
83.3% of the copied bytes; the gain comes from the 16.7% it would miss.
The metric is exactness/recall, not bpb.  See `COPY-ACCURACY.md`.

The remaining gap is the **gate**: a zero-training longest match can copy
78.4%, but it has no cost model.  A learned gate must choose when to copy
and which span, without losing the exactness guarantee.  That is the next
model problem, not another compression sweep.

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
| repo-grounded copy | `cml copy-lm --accuracy --pack-history ...` | 0.993 version / 0.871 cross, 100% exact | `test_copylm.py` |
| concept codec | `cml concept-codec` | 0.690 B/B frame, 21.31 B/decision, exact | `test_tpack.py` |
| template codec | `cml fill-copy` | exact; 0.122 B/B at 0.968 literals | `test_fillcopy.py` |
| Template Pack | `cml tpack` | 2,990 templates, 7,318 fills, 844 KB | `test_tpack.py` |
| pack MCP + diff | `cml tpack --diff`; `cml mcp --pack` | exact diff; `template://` + `pack_search` | `test_tpack.py`, `test_mcp.py` |
| install transfer | `cml tpack --score` | +0.163 literal bpb; net -0.038 | `TPACK-SCORE.md` |
| pack probe | `cml memory-probe --pack` | 0.804 total bpb with free ids | `PACK-PROBE-full.md` |
| context events | `cml literal-lm --events-only --event-context` | **0.9446 charged**, digest | `test_literallm.py` |
| pack-token LM | `cml struct-lm` | **1.0411** bits/B at 32.2M | `test_structlm.py` |
| struct bitstream | `cml codec encode/decode` | 64 KiB: 1.2217 payload vs 1.2157 model; digest | `test_cmlz.py` |
| events bitstream | `cml codec encode/decode --byte-model ...` | digest OK; **1.5297** on 64 KiB, 1.3801 charged full | `test_cmlz.py` |

## 2. What the research established

- Exact copying is a **data-structure** problem; the hash dominates learned
  pointers. The pack is the structural memory, not a compressor.
- Structural parity arrives with data: 2 MB mixed/byte gap 0.343; 8 MB gap
  0.022. Ten thousand steps at 2 MB overfit both arms.
- The byte reference is the frozen `-q2048` trunk: 1.109 on the 100 KB
  codebench slice, 0.974 on the 756 KB pack-probe slice.
- **Event-only prediction was the defect, not the budget** (§0d.1).
- **Pack size must be chosen with the table charged, on a holdout** (§0d.2-3).
- The event learning curve is still falling at 20k on validation
  (0.4492/0.3880/0.3688/0.3582 at 4k/8k/12k/16k), but the 256-span pack
  clears the total without it.
- **Fully exact lines are a different mechanism.** The span pack reaches
  8.8% at 1,024 spans, 5.6% at 256; 512 whole-line units raise it only to
  8.9% for +0.134 bpb. The template surface reaches 15.5% at 1.2092.
- The 48 MB mixed-vocab path stays closed: ~24k steps, OOM at batch 32.
- **The parse channel is the compression claim's missing term.** It costs
  0.4355 bpb at 256 spans; the smallest pack (128) charges 1.1752 total,
  still worse than the trunk 0.974 and the generative stream ~1.05.
- **The best parse model still loses.** An ideal coder over `(previous gap,
  previous span)` charges 3.386 bits/span at 128 spans = 0.1205 bpb, for a
  **1.0880** floor. A free parse would give 0.9675; every real parse costs
  at least 0.12. Retire the 0.9446 size claim (`CMLZ.md` §T3i).
- The generative bitstream is faithful: 1.2217 payload vs 1.2157 model on
  the 64 KiB slice, and ~1.047 expected on the full test (model 1.0411).
- A batched window forward is **not** bit-exact against a growing decode
  prefix. The encoder must step with the same prefix or the arithmetic
  decoder desynchronizes. This is a codec invariant.
- **The north star is the copy-or-generate LM, not bpb.**  With a 2 MB
  memory, the zero-training copy covers 78.4% of 100 KB held-out code at
  100% precision; the trunk's 77.8% top-1 becomes **90.9%** exact/byte,
  removing **58.9%** of its errors.  The copy is exact; the fallback is
  the trunk.  See §0g and `COPY-ACCURACY.md`.
- **The repo memory is the stronger copy source.**  A 90 MB pack of five
  git histories lifts coverage to **99.3%** on a held-out version and
  **87.1%** across files, at 100% precision; combined exactness is
  **0.997 / 0.942** vs the trunk 0.819.  The large pack uses a sorted
  rolling-hash index with verified candidates; a hash miss only lowers
  coverage.  See `COPY-REPO.md`.
- **The memory generalizes across projects.**  The same fastapi/requests/
  pytest pack covers **0.835** of `flask/app.py` and **0.892 / 0.888** of
  two `httpx` files at 100% precision; combined exactness is
  **0.925 / 0.957 / 0.953**.  It is a code memory, not a repo-specific
  overfit.  See `COPY-REPO-CROSS.md`.
- **The copy memory is the arity-0 concept memory.**  A concept is an
  exact template with typed holes (`hncm.r4`, `r6`, `r7`).  The pack is
  the arity-0 fragment; `templates.py` / `tpack.py` are the arity-n
  fragment.  On this repo, the template channel covers 0.713 of held-out
  bytes and 0.445 are known templates with new fills; the flat copy
  covers 0.877 and the union **0.954**.  The concept channel is
  complementary (+0.077), not a replacement.  This is representation,
  not reasoning: the next gate is a *choice* over (template, fill) with a
  learned event model.  See `CONCEPT-UNION.md`.
- **The complete concept policy is 2.63 B/decision, zero-training.**  The
  layout is fixed 0.342, lexicon fills 0.283, memory fills 0.030, and
  literals 0.345; the budget is 0.380 decisions/B.  The literal fills
  are the SFT target; the memory pointer is small at this scale.  The
  policy is exact by construction (layout coverage 1.000); the literal
  path's model exactness is the trunk's.  See `CONCEPT-POLICY.md`.
- **The concept codec is a product, not a ratio win.**  Fit a template
  pack on a repo, then encode a held-out 30 KB file exactly: 0.690 B/B frame,
  21.31 B/decision, table 125 KB charged once.  The table dominates on
  small files; the product is exact structure and auditability.
  See `CONCEPT-CODEC.md`.
- **DPO does not create the concept capability.**  SFT reaches 0.117-0.129
  fill accuracy and 4-6% on new combinations.  Aggressive DPO collapses to
  0.058 / 0.9%; conservative DPO ties 0.117 / 4.2%.  The next lever is
  the long-fill copy pointer, not a preference loss on a weak policy.
- **The copy-pointer ceiling is 0.751; selection is the gap.**  75.1% of
  held-out fills appear earlier in the context, but a trivial
  recent-same-kind pointer gets 0.099 and SFT gets 0.127.  The memory
  contains the fills; the model cannot select them.  A learned pointer
  over the context, not DPO, is the next lever.  See `EVENT-LM.md`.
- The compression/bpb track is a side note: its claims are a lower bound
  or a product cost, not a model capability.

## 3. Plan (ordered)

0. **North star — structural LM with exact structural memory.** Target:
   total ≤**1.004 bpb** on the 756 KB test (trunk 0.974 + 0.03), table
   charged once, exact round-trip, ≥15% fully exact lines.
   - **0.9446 was event+literal+table only. The parse channel costs
     0.4355, so the real charged stream is 1.3801. MISS.**
   - The struct bitstream is ~1.047 payload on the full test, ~1.17 with
     the 1,024-span pack charged. MISS on the 1.004 target, PASS as a real
     structural bitstream.
   - Exactness is an opt-in mode, not the compression objective (§0b).
1. **T3b0 — smoke** (≤1 min, every code change). Done.
2. **T3b / T3b2 / T3d — event scale, curve, data.** Done; see §0c.
3. **P1b — pack table charged.** Done; 256 spans chosen on a file holdout.
4. **T3g — line exactness.** Measured; kept as an opt-in mode
   (`EXACT-LINES.md`). Do not merge the tables by default.
5. **T3h-gen — generative LM.** Done: 1.0411 bits/byte at d512+drop+RoPE.
6. **T3h — arithmetic bitstream.** Done; `CMLZ.md`, `test_cmlz.py`.
   - Struct: digest PASS, 1.2217 payload on 64 KiB vs 1.2157 model;
     full-test payload ~1.047. This is the exact structural bitstream;
     the trunk is the compression product (`LEDGER.md`).
   - Events: digest PASS, but 1.5297 on 64 KiB and 1.3801 charged on the
     full test. Size gate MISS; the parse channel is the missing term.
   - Invariant: the encoder steps with the same prefix the decoder sees. A
     batched window forward desynchronizes the arithmetic decoder.
7. **T3i — settle the compression claim.** Done: **retired**.
   - The ideal order-1 parse floor is 1.0880 at 128 spans; the shipped
     order-0 gap coder gives 1.1752. The 0.9446 quote is dead.
   - `struct-lm` is the exact structural bitstream; `literal-lm` is the
     ablation that prices the event state.  The frozen trunk is the
     compression product (`LEDGER.md`).
8. **T3h2 — recipe checks.** Done/closed by budget.
   - Dropout bracket: 0.05/0.10 tie, 0.15 worse. 0.10 stays.
   - d640×12 + drop + RoPE + 20k: **cancelled**, killed at 11 min. The
     existing d640/10k row already loses to d512/20k+drop at 2× params.
   - Cost ≈2,000 s for no best-number move. No more 20k-step runs.
9. **T4 — zero-GPU consolidation.** Done: `LEDGER.md`.
   - The charged ledger is in §0f: repo memory/delta and the trunk are the
     real wins; the pack/struct/event/template arms are capabilities.
   - Template break-even is **178 MB**; below it, the 844 KB table loses.
   - The compute-vs-bpb frontier is the `runs/struct-lm-*` table; the best
     artifact per gate is d512+drop+RoPE at 32.2M.
10. **T1a — trunk context and domain.** Done; see §0f.
    - Code-only: 1.238 / 3.224 / 2.835 / 2.809 / 2.536 at 16 KiB.
    - Chunk 2,048 is best; no cheap random-access win.
11. **T1b — CMLP portfolio.** Done: `CMLP.md`, `test_portfolio.py`.
    - Stores the smaller of the struct stream and gzip plus 10 B.
    - Code 4 KiB: 1,109 vs 1,508; 16 KiB: 3,275 vs 4,582.
    - Prose 4 KiB: gzip wins.  The code arm is exact.
12. **T4b — template break-even.** Done; no local corpus crosses 178 MB.
    - The 90 MB history makes the 844 KB table 0.075 bpb; gain 0.038.
    - Keep the template channel exact-only, not a compression product.
13. **T5 — product hardening. CPU-only.** Repo memory/delta,
    CMLP fast arm, patch-guard breadth, cross-project install, MCP.
14. **T3c — factorized event output.** Closed; the factorized head lost
    1.2% in generative mode. Reopen only with a paid product gate.
15. **T6 — repo-grounded copy. DONE, ≤2 min inference.**
    - Used the 90 MB repo memory as the pack; held out
      `fastapi/routing.py` at HEAD (278 KB).
    - Coverage **0.993** with the file's earlier versions in the pack and
      **0.871** with its whole history removed; precision 1.000;
      combined exactness **0.997 / 0.942** vs the 2 MB pack 0.784.
    - **T6b done:** the same pack covers flask/httpx files at
      **0.835-0.892** and lifts the trunk to **0.925-0.957**; the
      memory is not repo-specific.  See `COPY-REPO-CROSS.md`.
    - The product is the **repo-grounded copy-or-generate LM**; the repo
      memory/MCP is the source.  See `COPY-REPO.md`.
16. **T7 — learned gate.** Only after T6: the zero-training copy covers
    87.1-99.3% but has no cost model. A learned gate must choose
    when/where to copy without losing exactness. This needs a small head,
    so it needs a paid budget, not the current inference cap.
17. **T8 — concept memory, arity n. Representation DONE, CPU.**
    - The pack is the arity-0 concept memory; `templates.py`/`tpack.py`
      are the arity-n fragment: exact fixed bytes plus typed holes.
    - Zero-training result: templates cover 0.713 of held-out bytes,
      0.445 are new fill combinations, flat copy 0.877, union **0.954**,
      concept-only **+0.077**.  See `CONCEPT-UNION.md`.
    - This is representation, not reasoning.
18. **T9 — concept reasoning gate. PAID, SFT then DPO.**
    - **SFT:** teacher-force the exact parse; heads = next template,
      per-slot fill, copy pointer for long fills, byte fallback.  Gate:
      ≥+10 points exact fill accuracy on held-out `(template, slot,
      fill)`, 100% round-trip, no bpb regression.
    - **SFT pilot done:** 0.117-0.129 fill accuracy, 4-6% on new
      combinations, 1.77-1.80 bits/B.  Stronger than type-count on new
      combinations (1.4%), but far from the gate.
    - **DPO pilot done; it is not the lever.** Aggressive (100 steps,
      lr 1e-5, beta 0.1) collapses to 0.058 / 0.9%; conservative
      (20 steps, lr 1e-6, beta 0.02) ties 0.117 / 4.2%.  DPO cannot
      create a capability SFT lacks.
    - **Copy-pointer diagnostic:** 75.1% of held-out fills appear earlier
      in the context; a trivial recent-same-kind pointer gets 9.9%; SFT
      gets 12.7%.  Selection, not vocabulary, is the gap.
    - **Next lever:** a learned pointer over the context.  DPO only after
      the pointer gives a strong SFT policy and hard pairs (both
      candidates exact).
    - Cost: ~30M event model, ~20k steps; paid.  T7 is the 1-step copy
      gate; T9 is the concept-level policy.
19. **T10 — complete policy budget. DONE, CPU.**
    - Zero-training policy: fixed 0.342, lexicon fills 0.283, memory
      fills 0.030, literals 0.345; 0.380 decisions/B, **2.63
      B/decision**; layout coverage 1.000 by construction.
    - The SFT target is the 0.345 literal fills; the memory pointer is
      only 0.030 at this scale.  The concept channel is structure, not a
      coverage win.  See `CONCEPT-POLICY.md`.

## 4. Queue

| id | hypothesis | command | pass signal | cost |
|---|---|---|---|---|
| ~~T3h~~ | arithmetic bitstream both modes | `cml codec encode/decode` | struct PASS; events digest PASS | done |
| ~~T3i~~ | retire or fund the parse channel | `CMLZ.md` gap table | **retired; floor 1.0880** | done |
| ~~T3h2a~~ | d640+drop+RoPE+20k | `struct-lm --d 640 ...` | **cancelled; killed at 11 min** | 0 |
| ~~T3h2b~~ | dropout bracket | `--dropout 0.05/0.15` at d384 | **tie/worse; 0.10 stays** | done |
| ~~T4~~ | charged product ledger | `LEDGER.md` | real wins isolated | CPU |
| ~~T1a~~ | trunk context/domain | 16 KiB, chunks 256-2048 | code-only; 2,048 best | done |
| ~~T1b~~ | CMLP portfolio | `cml cmlp encode/decode` | exact; code wins gzip | done |
| ~~T4b~~ | template break-even | `tpack` above/below 178 MB | **no local corpus pays** | done |
| ~~T6~~ | repo-grounded copy | `cml copy-lm --accuracy` + repo pack | **0.993 / 0.871; exact** | done |
| ~~T6b~~ | cross-project copy | flask/httpx held-out | **0.835-0.892; exact** | done |
| ~~T8~~ | concept memory (arity n) | `cml concept-union` | **union 0.954; +0.077** | done |
| ~~T10~~ | complete policy budget | `cml concept-policy` | **2.63 B/decision; exact** | done |
| **T9** | concept SFT + DPO | held-out (template, slot, fill) | ≥+10 pts fill accuracy; exact | paid budget |
| **T5** | product hardening | `cml repo/tpack/patch/mcp` | exact or refusal | CPU |
| **T7** | learned copy gate | copy head on the repo memory | keeps exactness, cuts checks | paid budget |
| ~~T3c~~ | factorized event head | `--factor` | lost 1.2% | closed |
| **RD1b** | cross-project install | `cml tpack --score --pack a --repo b` | ≥0.15 bpb, exact | CPU |

## 5. What not to do

- No event-only stream. Literal bytes are free context after trunk decode.
- No bpb/gzip comparison as the main goal; the north star is exact
  next-byte/recall, not compression ratio.
- No copy without an exact verification; a proposed span is accepted only
  if the bytes match.
- No pack-size claim without `charged_bpb`, and never select on the test.
- No width-only scaling. d640/10k loses to d512/20k+drop at 2× the params.
- No 20k+ run without dropout; it overfits (d384/32 MB 20k → 1.2353).
- No 48 MB mixed-vocab run; it OOMs at batch 32.
- No new base training; the frozen trunk is the byte fallback.
- No training run without a paid product gate (§0e).  The neural branch
  is frozen; T2 is inference only.
- No experiment whose expected gain is below seed noise (≈0.005 bits/B);
  read the existing run instead.
- No claim without an exact round-trip, a digest, or the table charged.
- No compression claim without the parse channel charged (§0d.6).
- No parse-model search below the conditional-entropy floor; 1.0880 is the
  best case for the measured context class, and it loses.
- No batched encoder forward for an autoregressive arithmetic stream; step
  with the decoder's prefix or the decode desynchronizes.
- Do not rename the factorized heads back to `type`/`span`/`byte` (§0d.5).

## 6. Commands

```bash
cd cml
uv run pytest tests

# --- compression model: lower bound, NOT the charged codec (1.3801) ---
uv run cml literal-lm --events-only --event-context \
  --pack runs/a02-256/artifacts/pack.bin --seed 0 \
  --d 192 --layers 4 --heads 4 --steps 10000 --batch 32 --seq 256 \
  --train-bytes 32000000 --test-bytes 756752 --tag=arch-p256

# --- compression smoke: run after every change ---
uv run cml literal-lm --events-only --event-context \
  --pack runs/a02-256/artifacts/pack.bin \
  --d 64 --layers 1 --heads 4 --steps 10 --batch 4 --seq 64 \
  --train-bytes 200000 --test-bytes 100000 --tag=arch-smoke

# --- generative: best recipe (1.0411) ---
uv run cml struct-lm --rope --dropout 0.1 \
  --pack runs/a02-1024/artifacts/pack.bin \
  --d 512 --layers 10 --heads 8 --steps 20000 --batch 32 --seq 256 \
  --train-bytes 48000000 --test-bytes 756752 \
  --tag=pack-1024-d512-48m-rope-drop20k

# --- generative smoke ---
uv run cml struct-lm --rope --dropout 0.1 \
  --pack runs/a02-256/artifacts/pack.bin --d 64 --layers 1 --heads 4 \
  --steps 5 --batch 4 --seq 64 --train-bytes 200000 --test-bytes 50000 \
  --max-new 60 --tag=smoke-rope

# --- bitstream: struct (self-contained with the embed flags) ---
uv run cml codec encode \
  --model runs/struct-lm-pack-1024-d512-48m-rope-drop20k/model.pt \
  --in slice --out slice.cmlz
uv run cml codec decode --in slice.cmlz --out slice

# --- bitstream: the parse bound (no model, no payload) ---
uv run cml codec bound \
  --model runs/struct-lm-pack-1024-d512-48m-rope-drop20k/model.pt \
  --in slice

# --- bitstream: events (digest PASS; size MISS) ---
uv run cml codec encode \
  --model runs/struct-arch-p256/model.pt \
  --byte-model runs/codec-byte-model-code-756752-d448-l8-q2048/model.pt \
  --in slice --out slice.cmlz
uv run cml codec decode --in slice.cmlz --out slice

# --- products ---
uv run cml codebench --repo /home/me/hncm/cml --max-bytes 2000000
uv run cml tpack --repo /home/me/hncm/cml --out /tmp/cml.tpack --search "def "
uv run cml tpack --score --pack /tmp/a.tpack --repo /home/me/hncm/cml
uv run cml pack fit runs/a02-1024/artifacts/pack.bin --out /tmp/pack-fit.bin
uv run cml memory-probe --pack runs/a02-1024/artifacts/pack.bin \
  --bytes 756752 --copy-bpb 0.974
uv run cml repo-delta --repo R --sample 100 --seed 0
uv run cml patch --base B --diff D --expect E

# --- repo-grounded copy: 90 MB memory, one held-out code file ---
R=/home/me/.cache/hncm/edit/repos
uv run cml copy-lm --accuracy \
  --pack-history "$R/tiangolo__fastapi.git:fastapi/routing.py;$R/tiangolo__fastapi.git:fastapi/dependencies/utils.py;$R/psf__requests.git:requests/models.py;$R/pytest-dev__pytest.git:src/_pytest/fixtures.py;$R/pytest-dev__pytest.git:src/_pytest/python.py" \
  --holdout "$R/tiangolo__fastapi.git:fastapi/routing.py" --holdout-mode both
uv run cml copy-lm --accuracy \
  --pack-history "$R/tiangolo__fastapi.git:fastapi/routing.py;$R/tiangolo__fastapi.git:fastapi/dependencies/utils.py;$R/psf__requests.git:requests/models.py;$R/pytest-dev__pytest.git:src/_pytest/fixtures.py;$R/pytest-dev__pytest.git:src/_pytest/python.py" \
  --holdout "$R/pallets__flask.git:src/flask/app.py;$R/encode__httpx.git:httpx/_models.py;$R/encode__httpx.git:httpx/_client.py" \
  --holdout-mode cross --stem COPY-REPO-CROSS

# --- concept memory: arity-0 copy vs arity-n templates ---
uv run cml concept-union --repo /home/me/hncm/cml --every 5
uv run cml concept-policy --repo /home/me/hncm/cml --every 5
uv run cml concept-codec fit --repo /home/me/hncm/cml --out /tmp/cml.tpack
uv run cml concept-codec score --pack /tmp/cml.tpack \
  --memory /home/me/hncm/cml --in /tmp/params.py

# --- concept SFT / DPO: the copy-pointer ceiling ---
uv run cml event-lm --train-bytes 2000000 --test-bytes 100000 \
  --steps 300 --batch 32 --seq 128 --d 192 --layers 4 --heads 4 \
  --dpo --dpo-steps 20 --dpo-lr 1e-6 --beta 0.02
```

Artifacts: `runs/struct-arch-p256/` (compression model + config),
`runs/struct-lm-<tag>/` (generative model, config, sample). The 256-span pack
is committed at `runs/a02-256/artifacts/pack.bin`; `runs/a02-1024` is the
full pack. `cmlz.py` is the container; `reports/cmlz-bench.json` is the 64 KiB
round-trip measurement.

## References

- `cml/reports/CMLZ.md`: bitstream format, measured sizes, parse charge.
- `cml/reports/STRUCT-LM.md`: generative variants, scaling, samples.
- `cml/reports/EXACT-LINES.md`: exact-line mode and its cost.
- `cml/reports/PACK-SELECT.md`: file-level pack selection.
- `cml/reports/LITERAL-LMconfirm-p256.md`: compression confirmation.
- `cml/reports/COPY-REPO.md`: repo-grounded copy coverage and exactness.
- `cml/reports/COPY-REPO-CROSS.md`: cross-project copy coverage.
- `cml/reports/CONCEPT-UNION.md`: arity-0 copy vs arity-n concept coverage.
- `cml/reports/CONCEPT-POLICY.md`: the complete policy's decision budget.
- `cml/reports/CONCEPT-CODEC.md`: the exact concept codec product.
- `TODO11.md`: P2/T2/P1/T1e/RD1, data scale, event-only resource path.
- `TODO10.md`: previous plan and the B1/T0-T1d/TP1 record.
- `TODO9.md` §15-16: copy-head and template-fill research.
- `products/template-pack/README.md`: product surface and limits.
