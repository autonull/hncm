# CoLib — the Concept Library Model

Status: 2026-12-04. Design contract, experiment program, and product
plan. The results are in this file and in `RESULTS-*.md`; the negative
ledger is `RESULTS-NEGATIVE.md`. This directory is the source of truth
for the goal. `TODO*.md` are milestone ledgers; they serve this
document.

## 0. One sentence

**A byte-level language model whose working vocabulary is a persistent,
exact, MDL-priced library of concepts, trained and generated end to end
by one event distribution.**

## 1. The breakthrough

The breakthrough is not a component. It is the closed loop:

```
raw bytes ──► induce library ──► parse to events ──► train cortex
     ▲                                                    │
     └──────────── re-parse ◄── admit/prune ◄── price ◄───┘
                              │
                              ▼
              one cortex ──► generate events ──► exact bytes
                         └──► encode events ──► exact bytes
```

One model, one distribution, two duties: it generates and it codes.
The concept library is data, not weights. Every emitted span is exact
and attributable. The cortex learns *where to copy* and *when to
compute*, not *what the bytes are*.

The claim to falsify:

> At equal inference compute, CoLib matches a byte transformer's
> held-out bpb on structured data and wins on code/JSON, while every
> emitted span is exact and attributable, and domain adaptation costs a
> pack-sized artifact plus a short multi-domain fit, not a full model
> run.

**Definition of done for the technique:**

1. One cortex trained from raw bytes; no pretrained LLM, no tokenizer.
2. A library induced or fit for the domain and charged in the result.
3. Generation of valid code/JSON with byte-level provenance.
4. Exact encode/decode from the same cortex and library.
5. Install, delete, or swap a pack and change behavior with a short
   pack-aware fit, not a full model run.
6. A second seed and a fixed holdout for every headline number.

## 1b. The pack LM result (2026-12-04)

A byte-native LM whose vocabulary is a learned pack beats a matched dense
byte LM at 20M (14.4M in the `d384 l8` preset) on held-out text and code:
text `1.4732` vs `1.5685` (charged `−0.0949`), code `1.0637` vs `1.1183`
(`−0.0531`), two seeds, exact. At 5M the text win is absent (`+0.0158`
at 9 MB); at 20M it is present at 90 MB. The C curve (250M / 500M tokens)
erodes the gap to `−0.0704 / −0.0571`, so the data scaling law is not supported;
the paper is A+B. The pack is a text-domain vocabulary; on code it is
generic (pack swap `+0.0033` at matched 32 MB).

## 2. The technique: concept-event language modeling

### 2.1 Event algebra

```
event  := Concept(id, fills...) | Literal(byte)
fill   := event
```

- A concept is a discrete index into stored bytes. Arity-0 is a fixed
  span; arity-n is a template with typed slots.
- A literal is one byte from the byte expert.
- Expansion is exact by construction: template bytes + recursively
  expanded fills. There is no learned residual that can alter output.

The event distribution factorizes:

```
p(event) = p(template) × Π_i p(fill_i | template, slot i)
p(unit)  = g_t × p(concept | h_t) + (1 − g_t) × p_byte(b | h_t)
```

`g_t` is the copy gate. A concept emission writes known bytes; an escape
writes one byte. The same factorization codes and generates.

### 2.2 The loop

Given corpus `D`, library `L`, cortex `θ`:

1. **Parse.** For each `x ∈ D`, find the event sequence that minimizes
   `-Σ log p_θ(e_t | e_<t) + λ·storage(e_t)` under `L`. The parser is a
   DP/Viterbi over the concept lattice. This is the only place the
   source bytes are read.
2. **Train.** Update `θ` by NLL on the event sequence and literal bytes.
   The gate learns copy versus escape; the byte expert learns the tail.
3. **Induce.** Propose concepts from fallback hotspots and frequent
   event n-grams; abstract templates by anti-unification; price each
   candidate on held-out data:
   `ΔDL = bits_saved − λ·8·storage`. Admit iff `ΔDL > 0`; prune when
   realized utility is negative.
4. **Re-parse** with the new library and prices. Repeat until held-out
   DL stops falling.

The objective is the event NLL plus the charged library:

```
L(θ) = −Σ_t log p_θ(e_t | e_<t) − Σ_lit log p_b(b | h_t)
ΔDL(c) = bits_saved(c | θ) − λ · 8 · storage(c)
```

A concept is admitted iff `ΔDL > 0` on held-out data. The charge is not
a gradient term; it is an admission rule. This keeps the library honest
without making the optimizer pay for discrete growth.

This is hard-EM with a discrete library. The charge is the
anti-collapse regularizer: a concept must earn its bytes. The parser is
frozen per epoch to avoid non-stationary targets; parses are replayed.

### 2.3 Generation

```
sample event e_t ~ p_θ(· | h_t)
  Concept(id)   -> write library[id] verbatim
  Concept(t, f) -> write template, recursively sample fills
  Literal(b)    -> write byte b
stop at EOS or the requested length
```

The gate rejects low-confidence copies; rejected proposals fall back to
the byte expert. Concept emission writes known bytes, so it is exact and
costs one decision per span. Provenance is native: every output byte is
tagged `copy@offset` or `~neural`.

### 2.4 Coding

```
parse x under θ,L -> event ids + literal bytes
                  -> arithmetic code with the same p_θ
decode            -> exact x, verified span by span
```

The codec is the same model run with a source. It is a proof of
exactness and a product byproduct, not the objective.

### 2.5 Why this is one technique

A pipeline would be: tokenizer, then LM, then a separate codec. CoLib is
one distribution over events. The same `p_θ` prices the parse, codes the
stream, and samples generation. The library is the only domain-specific
artifact. That is what makes exactness, provenance, and adaptation
architectural rather than post-hoc.

## 3. Why it is novel

Five properties. Each neighbor has some; none has all (`hncm.r7.md`).

| property | CoLib | BLT/H-Net | LCM | DreamCoder | RAG | Dyn. vocab |
|---|---|---|---|---|---|---|
| exact identity | **yes** | no | no | yes | no | no |
| persistent | **yes** | no | no | yes | no | no |
| holes / abstraction | **yes** | no | no | yes | no | no |
| MDL growth | **yes** | no | no | yes | no | no |
| neural scale | **yes** | yes | yes | no | yes | yes |

The delta is the synthesis: a neural cortex over exact, hole-bearing,
persistent concepts whose library is grown by held-out description
length. Nearest neighbors each own one row; no one owns the table.

## 4. What the experiments established

These are design rules. Each one killed a simpler design.

| finding | evidence | rule |
|---|---|---|
| A dense latent span code collapses; it is a permutation-invariant mean | `REPORT.md` v6 | identity must be discrete and exact at the interface |
| Count rows cannot share strength; 0.912 coverage wall | `cml/reports/MEMORY-GATE.md` | price with content-derived neural embeddings |
| A static pack alone is not a win: +0.25 bpb at best | `cml/reports/COVERAGE.md` | selection from context is the lever, not vocabulary size |
| Verified copy is 100% precise and cuts bytes/step 1.56x | `cml/reports/COPY-LM-JOINT.md` | verify before emit; a rejected proposal costs a byte compare |
| Zero-training copy covers 0.78–0.99 of held-out bytes exactly | `cml/reports/LEDGER.md` | memory works; the gate is the problem |
| Concepts add +0.077 over flat copy; 44.5% of held-out bytes are known templates with new fills | `cml/reports/CONCEPT-UNION.md` | holes and composition are real |
| Event-fill SFT reaches 0.127 against a 0.751 copy ceiling | `cml/reports/EVENT-LM.md` | selection, not vocabulary, is the gap |
| The trained 512 pointer copies 0.62 at 1.7334 B/decision, exact | `cml/reports/POINTER-CODEC-a512.md` | exact concept emission works end to end |
| At ~5M params on the same split, the q512 pointer is 1.573 charged bpb mean (two seeds) vs 1.694 for the byte trunk (−0.121), 0.617 exact copy, 1.73x fewer decisions | `colib/RESULTS-1H.md` | the strong −0.10 code gate is met on two seeds at 5M; it reverses at 20M |
| Free generation parses 0/32 across prompts, temperatures, top-k, 5.2M/20M | `colib/RESULTS-GATES.md` | the pointer is a teacher-forced codec, not a valid-code generator |
| Zero-shot pack swap is 1.44 bpb worse on the repo holdout | `colib/RESULTS-GATES.md` | the head is pack-specific; content embeddings are not enough |
| Cross-project install misses; zero-shot packs lose | `cml/reports/TPACK-SCORE-CROSS.md` | fit or induce the pack for the domain |
| Pack coverage rises 0.62 → 0.82 from 512 → 2048 units, but static bpb barely moves | `cml/reports/COVERAGE.md` | capacity is necessary, selection is sufficient |
| A byte-native pack LM is charged-win at 5M / 32 MB: 1.2643 vs 1.3273, −0.0615, 2 seeds | `cml/reports/STRUCT-LMpack-256.md` | the pack is an LM vocabulary win |
| The 5M text pilot loses at 9 MB (+0.0158); 20M wins: 1.4732 vs 1.5685, −0.0949 | `cml/reports/STRUCT-LMb1-text-s0.md` | the text reversal is parameter-scale dependent |
| The 20M code win: 1.0637 vs 1.1183, −0.0531, 2 seeds | `cml/reports/STRUCT-LMb1-code-s0.md` | the reversal survives on code at 20M |
| The 250M/500M C curve erodes the gap to −0.0704/−0.0571 | `cml/reports/STRUCT-LMc1-text-250m-s0.md`, `...-500m-s0.md` | no data scaling law; the paper is A+B |
| Pack swap: the text pack wins text by 0.0509 at matched 32 MB; code is within 0.0033 | `cml/reports/STRUCT-LMx-text32-on-text-s0.md` | text is domain-specific; code is generic |

The negative results are load-bearing: v6, v9, event-fill, zero-shot
install, and cross-project install each removed a design that looked
reasonable.

## 5. Architecture

```
bytes ──► L0 Realizer (small): exact parse, ids + literals,
           arithmetic emission, verification
              │
              ▼
         L1 Cortex (the scale): decoder transformer over events
              event = (id, fills) | literal
              predicts next event, escape, and gate
              │
              ▼
         Library: exact bytes, content embedding, usage, provenance,
                  DL cost, typed holes
              ▲
         Librarian: propose → abstract → price on held-out → accept/prune
```

- **L0 Realizer.** Small, ~10M in the full design. Parses, verifies,
  emits. In v0 it shares the cortex backbone.
- **L1 Cortex.** All scale lives here, but each step covers a span. The
  content encoder makes `e_c = Enc(bytes_c)`; a new concept is a new
  point, not a cold parameter row.
- **Library.** Versioned pack: exact bytes + holes + provenance +
  charge. Arity-0 spans are the current pack; arity-n templates are the
  composition layer.
- **Librarian.** Wake–sleep induction. Not in v0; E2.

v0 scope: arity-0 concepts, frozen pack, neural cortex, copy-or-compute
gate. No librarian. No holes. This is the smallest model that tests the
central claim.

Reuse map:

| component | existing code |
|---|---|
| lexicon, parse, arithmetic coder | `cml/codec.py` |
| content encoder, pointer LM, exact codec, sampling | `cml/pointer.py` |
| verified copy gate | `cml/copylm.py` |
| arity-n templates and fills (E1) | `cml/templates.py`, `cml/tpack.py` |
| corpora, runs, reports, provenance | `cml/cml.py` |
| pack induction and pricing | `cml/packdoctor.py`, `cml/codec.py` |

Code stays in `cml/` until a second caller exists. This directory holds
the contract, the experiment log, and the gates.

## 6. Product harvest

Every phase must ship a usable artifact. A research result alone is
not a deliverable. The product sheets, the evaluation matrix, the
P0–P9 ledger, the harvest order, and the decision live in
`../products/README.md`; this document is the goal and the contract.

Two anchors ship: the exact codec (P1/P3) and the exact repo memory
(P6). P2 adds a 34 s domain fit and P8 an exact OOD cost; P4 ships as
a sound completer with a 102 s data fit. The quality claim (P0) is
falsified at 20M; the compression and speed claims are dead. P5, P7,
and P9 are not productized.

A product claim must name its gate and its baseline. No claim without
a charged pack and a fixed holdout.

## 7. Experiment program

### E0 — parity at equal scale (the decisive test)

**Question:** at matched parameters, and again at matched inference
compute, does the concept-event cortex match a byte transformer on
held-out bpb while emitting exact concepts?

**Status: FAIL at 20M.** The 5M code arm passed (`RESULTS-1H.md`):
1.652 mean charged bpb (two seeds) vs 1.694, the strong −0.10 gate.
The **code scale fails** (`RESULTS-CODE-20M.md`): at 20.1M the pointer
is 1.673 charged bpb vs 1.550 for the 21.9M byte trunk (+0.123); the
5M −0.120 win reverses because the pointer overfits the 7.24 MB split
(train loss 0.917, held-out 1.589). The **text control fails**
(`RESULTS-TEXT.md`): 1.953 vs 1.827 (+0.127 equal-param, +0.099
equal-FLOPs). Free generation and zero-shot pack swap fail
(`RESULTS-GATES.md`); the constrained completer is separate
(`RESULTS-COMPLETE.md`).
**E0 verdict: the equal-quality LM claim is dead at 7-10 MB of training
data.** Keep the auditable codec (P1/P3) and the pack adapter (P2);
publish the negative. The compression and fast-decode claims are also
falsified (`CODEC-BASELINES.md`). A head-fit adaptation is no longer on
the critical path.

**Arms** (same corpus, same split, seed 0):

1. Byte transformer baseline, ~30M params, byte-level.
2. CoLib: byte trunk + 512/2048 concept pack + pointer and gate,
   ~30M total params (the pointer head is inside the budget; the pack is
   not parameters).

Match total parameters first. Then report measured FLOPs/byte. For the
equal-compute claim, size a second baseline to CoLib's measured
FLOPs/byte, or interpolate quality over three baseline sizes. Two
comparisons, both reported:

- **equal parameters**: does the concept channel improve quality?
- **equal FLOPs**: does it improve quality per unit of inference?

**Corpora:** code (7.24 MB train / 756 KB held-out), JSON/TOML
structured slice, enwik8 10 MB as the text control. Frozen splits.

**Metrics:**

- payload bpb and charged bpb: `(payload bits + 8 × pack bytes) / bytes`;
  model weights are reported separately, as in LLM economics;
- concept byte coverage: fraction of output bytes emitted as concepts;
- sequential steps per byte;
- exactness: 100% of concept emissions verify;
- provenance: every output byte tagged;
- GPU-hours and wall-clock per arm.

**Gates:**

| gate | pass | if it fails |
|---|---|---|
| G0 text parity | charged bpb ≤ equal-FLOPs baseline + 0.03 | narrow the claim to structured data |
| G0 code/JSON | charged bpb ≤ equal-FLOPs baseline − 0.10 | the channel is not a quality win |
| G1 coverage | ≥0.50 bytes on code, ≥0.30 on text | the channel is decorative; stop |
| G2 shuffle | permuted concept ids cost ≥0.20 bpb | identity is not load-bearing; stop |
| G3 exactness | 100% verified, zero mismatches | implementation defect; fix before tuning |
| G3b generation | code compiles and JSON parses at no worse than the baseline | quality lost in sampling; fix the decode policy |
| G3c provenance | 100% of bytes tagged; 100% of copy tags resolve | the audit claim is false; stop it |

**Ablations** (code corpus, one variable each, single seed; mechanism only,
not headline numbers):

| ablation | variable | question |
|---|---|---|
| pack size | 512 / 2048 / 4096 | does coverage buy quality or only compute? |
| gate | on / off | is the copy decision load-bearing? |
| embeddings | tied content / free rows | does zero-shot install survive? |
| input | event stream / raw bytes | is the cortex using concept structure? |
| parse | greedy / DP | does selection at parse time pay? |

**Kill rule:** if G0 text misses by more than 0.10 bpb after one scale
sweep, the equal-quality LM claim is dead. **Triggered 2026-11-30:**
text is +0.127 equal-param, code is +0.123 at 20M. Keep the
exact-memory products and publish the negative. If G1 < 0.30, stop the
unified model.

**Cost:** minutes for the code bpb arm (done), hours for generation
and JSON, days for scale and text. One scale sweep, three corpora, two
seeds.

At ~5M params on the same code split, the **q512 pointer is 1.573
charged bpb mean across two seeds (1.561–1.586) vs 1.694** for the
4.86M byte trunk: **−0.121 bpb**, with 0.617 exact copy and 1.73x fewer
decisions. The seq-256 seeds are 1.639–1.666. See `RESULTS-1H.md`. The
1.265 bpb figure is a 19.5M trunk on 48 MB, not an equal-parameter
baseline.

This meets the **−0.10 strong code gate on two seeds**. Free
generation (2/32) and zero-shot pack swap still fail; the constrained
completer returns a valid program for 16/20 headers (3/20 with a
statement); a 102 s fit reaches 20/20 statements
(`RESULTS-COMPLETE.md`).

### E1 — holes and composition

Fit arity-n templates; parse to `(template, slot, fill)` events; train
the cortex over the nested events. Test a held-out slot-combination
split: combinations seen in test but never in train.

**Gate G4:** +10 points on held-out slot combinations over the flat
baseline, at equal compute. If it fails, stay arity-0 and publish the
negative. Unlocks P4 and P7.

### E2 — librarian and pack ops

Wake–sleep induction with anti-unification; admit only on held-out DL
decrease; install, detach, diff, delete. Benchmark adaptation: a new
API, repo, or schema.

The zero-shot install test failed: the repo-fit pack is 3.513 charged
bpb vs **1.997** for the q512 code pack on the repo holdout. A head-only
fit recovers to 2.407. A **75:25 source-replay fit for 1k steps** keeps
code at **1.589** (base 1.586) and improves repo to **1.887**: the
adaptation target passes, exact on both, in ~1.5 minutes. A 2k fit
reaches repo 1.851 but costs 0.031 on code. See `RESULTS-GATES.md`.

**Gate G5 passes:** the pack fit reaches repo 1.887 while LoRA r8
reaches 2.264 at the same ~90 s; LoRA improves code to 1.573 but does
not adapt the target. Caveat: one seed, untuned LoRA. Unlocks P2, P6,
P8.

### E3 — scale and capability

Equal-FLOP scaling check against an H-Net/BLT-style patch baseline; a
second seed; a capability test on held-out composition. This is the
paper gate, not a product gate. No big claim before E3.

## 8. Potential results

| tier | result | evidence required | products |
|---|---|---|---|
| **minimum** | an exact concept-memory codec on code: 0.5+ coverage, parity within +0.03 bpb at 5M, provenance, exact codec | G0 code, G1, G3, G3c | P1, P3, P6 |
| **strong** | a 0.10 bpb win on code at 5M, valid generation, 2x fewer sequential steps, holes +10 points, pack adaptation beats LoRA | G0 code/JSON, G3b, G4, G5 | P2, P4, P5, P7 |
| **breakthrough** | text parity within +0.03 bpb at equal compute, structured win, induction lowers held-out DL across domains, a 30M model + 20 KB pack competitive with much larger byte models at equal or lower inference FLOPs on structured data | G0–G5, E3, second seed | all |
**Outcome (2026-11-30):** the minimum tier holds at 5M. The strong
tier holds at 5M but reverses at 20M on the same split (+0.123 charged;
`RESULTS-CODE-20M.md`). The breakthrough tier fails on text
(`RESULTS-TEXT.md`). The quality claim does not survive scale on
7-10 MB.

**Outcome (2026-12-04):** the A and B rungs pass: the byte-native LM
with a learned pack wins charged bpb on text (`−0.0949`) and code
(`−0.0531`) at 20M / 14.4M params, two seeds, exact. The C curve
erodes the gap to `−0.0704 / −0.0571` at 2.5/5.5 epochs, so the data scaling law is
not supported; the paper is A+B. The pack is a text-domain vocabulary,
generic on code (pack swap `+0.0033`). The full C (1B) is unrun.

A breakthrough is not "beats GPT." It is: **a new architecture that is
competitive at equal compute, exact, auditable, and adapted by data
instead of gradients.** If it only wins on structured data and
adaptation, that is still a strong result and a real product.

## 9. Evaluation protocol

- Fixed holdouts; two seeds; report mean and spread, not one run.
- Charge the pack. Report model weights separately.
- `FLOPs/byte` is analytic forward FLOPs per output byte. The primary
  comparison is equal FLOPs/byte: size or interpolate the baseline to
  CoLib's measured cost. Report equal-parameter results too.
- `bits-to-adapt` is `(held-out bits after − held-out bits before) /
  held-out bytes`; lower, ideally negative, is better. Report wall-clock
  and pack bytes with it.
- Report payload bpb, charged bpb, coverage, sequential steps/byte,
  exactness, provenance, GPU-hours.
- Generation validity: compile rate for code, parse rate for JSON.
- No test tuning. A gate is pre-registered before the run.
- A run without a seed, config, and artifact is not evidence.

## 10. Can we achieve it?

**Proven (measured, `RESULTS-NORTHSTAR.md`).** One cortex serves both
duties: exact codec at 0.6269 copy and generation at 100% tag coverage
on the same weights; 113,697 contiguous tags with 0 mismatches; a new
pack absorbed by 1,000 steps of 75:25 replay (code 1.5886 vs 1.586,
repo 1.8871 vs 1.997), both exact.
**Proven (2026-12-04).** The byte-native pack LM is charged-win at
20M / 14.4M params on held-out text (`1.4732` vs `1.5685`, charged
`−0.0949`) and code (`1.0637` vs `1.1183`, `−0.0531`), two seeds,
exact; the 5M text arm is absent (`+0.0158`), so the reversal is
parameter-scale dependent. The C curve erodes the gap to `−0.0704 / −0.0571` at
5× tokens; the data scaling law is not supported. The text pack is
domain-specific (`+0.0509` at matched 32 MB); on code it is generic
(`+0.0033`).

**Proven.** Exact concept emission; content-addressed install; neural
pricing; 0.62–0.99 exact copy coverage; a verified gate with 100%
precision; pack induction; arithmetic framing; provenance; a
parameter-matched code result at 5M: the q512 pointer is 1.573 charged bpb mean (two seeds) vs 1.694
(−0.121) at 1.73x fewer decisions, meeting the strong −0.10 gate (it
reverses at 20M); a 1.5-minute 75:25 source-replay fit adds a
repo pack at +0.003 source and −0.110 target, beating LoRA r8 (2.264)
at the same ~90 s (`RESULTS-1H.md`, `RESULTS-GATES.md`); a sound,
complete-by-construction decoder: 16/20 valid programs at 32+ B with
the shipped decode (3/20 with a statement), 0 tag mismatches, exact
round-trip; a 102 s docstring-free fit moves statement bodies to
20/20 (`RESULTS-COMPLETE.md`).

**Plausible.** The exact codec is useful as an auditable and
provenance product; a small cortex over events wins on sequential
depth, pack size, and adaptation; generation quality improves with
holes or a constrained decode.

**Unproven.** semantic generation quality (0/20 non-docstring bodies;
free 0/32; `RESULTS-COMPLETE.md`); generation quality at 5.2M/20M;
zero-shot
pack swap (repo pack 3.513 vs 1.997); the LoRA comparison for G5; holes
at scale; induction that lowers held-out DL.
**Falsified.** bpb parity at 20M. On code the 512 pointer is 1.673
charged vs 1.550 for the 21.9M byte trunk (+0.123), reversing the
5M win; the pointer overfits the 7.24 MB split
(`RESULTS-CODE-20M.md`). On enwik8 text the pointer is 1.953 vs 1.827
(+0.127 equal-param, +0.099 equal-FLOPs; `RESULTS-TEXT.md`). The
equal-quality LM claim is dead at 7-10 MB of training data.

**Falsified.** compression as the product: the exact codec frame is
152,156 B vs xz -9e 129,916 B (+14.6%) and zstd -19 132,616 B
(+12.9%), at 250x the encode time and 11,000x the decode time
(`CODEC-BASELINES.md`). It is an auditable codec, not a compressor.

**Out of scope.** Frontier general-model quality on one 3080. A claim
that this beats GPT-scale models.

**Honest answer:** the auditable codec (P1/P3) and the pack adapter
(P2) are achievable on this hardware and are worth shipping. The
equal-quality LM and compression claims are not. No, a general frontier
LM is not. E0 settled the difference for minutes, not weeks.

## 11. Risks and kill criteria

| risk | sign | response |
|---|---|---|
| structural bpb gap | E0 text or code misses after scale | narrow to structured; publish negative |
| concept channel decorative | G1 coverage <0.30 | stop the unified model; keep exact copy |
| identity not load-bearing | G2 shuffle <0.05 bpb | the ids are cosmetic; stop |
| gate collapse | gate accepts everything or nothing | fix gate loss and features before tuning |
| parse instability | targets shift every epoch | freeze pack per epoch; replay parses |
| pack overfit | held-out DL falls while test rises | admission only on held-out; cap growth |
| induction cost | candidate scan dominates | reuse GPU scan; cap candidates per cycle |
| hardware | 30M does not fit with the event cache | gradient checkpointing, AMP, shorter seq |
| claim drift | a gate becomes the goal | this document is the goal; gates are instruments |

## 12. Order of work

0. **DONE (two 12-minute runs at 5M):** the strong code result.
   The q512 pointer is **1.573 charged bpb mean (two seeds) vs 1.694**
   for the byte trunk (−0.121), with 1.73x fewer decisions and exact
   0.617 copy. **It reverses at 20M (+0.123; `RESULTS-CODE-20M.md`).**
   The seq-256 seeds are 1.639–1.666. See `RESULTS-1H.md`.
1. **Generation: free fails; the constrained completer works.** Free
   samples parse 2/32 and free-running diverges from a real parse in
   ~2 elements (top-1 0.484). `pointer.complete` now prices the
   structural closer and returns a **valid MAP program 16/20** over
   held-out headers (3/20 with a non-docstring statement), exact and
   attributed. `pointer-genfit` (3,000 steps, 102 s) removes
   docstrings from the train text; with a repeat
   penalty, statement bodies move 0/20 -> **20/20**; hole prompts
   add a statement 9/10; semantic correctness is untested. Typed
   holes (E1) stay gated.
2. **Pack-swap gate: G5 passes.** A 75:25 / 1k fit keeps code at
   1.589 (base 1.586) and moves repo from 1.997 to 1.887, exact, in
   ~90 s. LoRA r8 at the same time reaches repo 2.264 and code 1.573.
   Zero-shot still fails.
3. **Days:** scale to 20M and add the text control. Both are **done and
   negative** (`RESULTS-CODE-20M.md`, `RESULTS-TEXT.md`). The 5M code
   win does not survive scale; the equal-quality claim is dead at
   7-10 MB. Stop this branch. The surviving work is the exact-memory
   line (P1 exactness, P2 adapter, P3 provenance) and a published
   negative. The compression claim is falsified (`CODEC-BASELINES.md`).
4. **Weeks:** holes and librarian are **gated off**: the generation and
   adaptation gates did not pass at scale. Do not start them on this
   axis.

## 13. Working rules

- One source of truth: this document for the goal; `TODO*.md` for
  milestones; reports for numbers.
- Pre-register the gate. Report pass or fail, not a narrative.
- Charge the pack. Report weights separately.
- Fixed holdouts, logged seeds, saved artifacts.
- Suspect an implementation defect before tuning.
- A negative result is a result. Stop the branch that fails.
- Do not let a metric table rename the North Star.

## 14. Evidence index

- `hncm.r7.md` — CoLib, the full synthesis with typed holes and the
  librarian.
- `hncm.r6.md` — CMT, the 3080-feasible concept-memory transformer.
- `hncm.r4.md` / `hncm.r5.md` — vocabulary-as-data and the ledger.
- `REPORT.md` — v6 collapse and the early gates.
- `cml/reports/LEDGER.md` — the consolidated product ledger.
- `cml/reports/COVERAGE.md` — pack size, coverage, why static packs do
  not pay.
- `cml/reports/MEMORY-GATE.md` — the sparsity wall and the id-price
  negative.
- `cml/reports/COPY-LM-JOINT.md` — verified copy, 100% precision.
- `cml/reports/CONCEPT-UNION.md` — templates vs flat copy.
- `cml/reports/EVENT-LM.md` — the event-fill negative and the 0.751
  copy ceiling.
- `cml/reports/POINTER-TOPK-a512-s8000.md` — the trained 512 pointer.
- `cml/reports/POINTER-CODEC-a512.md` — exact codec, T12 gate.
- `cml/reports/POINTER-REPO.md` — repo holdout, 0.556 copy at 512.
- `cml/reports/POINTER-PACK1024.md` — 1,024 pack loses 0.272 bpb.
- `cml/reports/CODEC-BASELINES.md` — the codec vs gzip/xz/zstd.
- `RESULTS-NORTHSTAR.md` — the north star measured in 37 s: two duties,
  100% attribution, 90 s pack adaptation.
- `RESULTS-COMPLETE.md` — sound completion: 16/20 base (3
  statements), 20/20 after a 102 s docstring-free fit.
- `RESULTS-NOVELTY.md` — P8: payload cost 1.59-1.81 in-domain vs
  4.11 OOD, exact.
- `RESULTS-ADAPT.md` — P2: 34 s fit, target −21% payload bpb, exact.
- `../products/README.md` — every product, the evaluation matrix,
  the ledger, and the decision on one page.
- `RESULTS-NEGATIVE.md` — every falsified claim, one page, no new compute.
- `RESULTS-1H.md` — the parameter-matched code win and its caveats.
- `RESULTS-CODE-20M.md` — the 5M code win reverses at 20M.
- `RESULTS-TEXT.md` — the E0 text control: parity fails at 20M.
- `cml/reports/TPACK-SCORE-CROSS.md` — cross-project install miss.
- `cml/reports/STRUCT-LMpack-256.md` — the 5M charged pack win.
- `cml/reports/STRUCT-LMa1-p256-s0.md` — the A seed-0 rerun.
- `cml/reports/STRUCT-LMb1-text-s0.md` — the 20M text reversal.
- `cml/reports/STRUCT-LMb1-code-s0.md` — the 20M code reversal.
- `cml/reports/STRUCT-LMc1-text-250m-s0.md` / `...-500m-s0.md` — the C curve, the gap erodes.
- `cml/reports/STRUCT-LMx-text32-on-text-s0.md` — the matched pack swap.
