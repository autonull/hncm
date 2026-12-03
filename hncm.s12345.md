## Verdict

**s5 is the most promising core — but its central deletion overreaches, and the repo's own record says exactly why.** The right move is a hybrid: **s5's mechanism + s3's policy formulation and certificates + s2's product discipline + s1's regime fix as a second track.** Reject s4. And the hybrid's decisive experiment is not a new invention — it is **the one ablation colib pre-registered and never ran** (`embeddings: tied content / free rows — does zero-shot install survive?`, E0 table). That makes it defensible under §7's "no new axis" rule.

I verified the load-bearing numbers against `colib/README.md`, `products/copy-lm/README.md`, and `products/pointer-adapt/README.md`. They check out — with one nuance that changes the design.

## Scorecard

| Doc | Core bet | Grounded? | Fatal flaw / risk | Verdict |
|---|---|---|---|---|
| **s1 AC-1** | P0 was data-starvation, not architecture; buy quality at scale | Arithmetic checks out (6ND, tiers); 20M on ~2M tokens ≈ 0.1 tok/param is wildly overparameterized | Tier A/B (64–1024 H100s) violates the meager-compute constraint; it's a fundraising spec | **Keep the PoC discipline as Track 2; reject the scale framing as this project** |
| **s2 Ledger-LM** | Certificates, not quality; tiny router + count tail | Demo suite cheapest; honest scope | Kept the id-coupled pointer runtime and an optional fit — s3/s5 diagnose that coupling as the zero-shot failure | **Keep product/demo discipline; replace the router** |
| **s3 ExoLM** | Content-addressed pack + match-feature policy → gradient-free install *by construction*; DP-oracle free labels | Strongest certificate (behavioral unlearning via transcript SHA); training recipe grounded in v7 DP findings | D2's fixed "≥0.3 bpb per 10×" slope is too strong — COVERAGE.md shows static bpb barely moves with pack size | **Strongest architecture core; merge** |
| **s4 AWA** | Lexicon/Weave/Loom; refactor "gotcha" vs Llama-3-8B | Same inversion, inflated | "Zero-hallucination," "infinite context," "faster as data grows" all violate §10; the 15% mutation baseline is fabricated; the refactor task is a strawman — `patch-guard`/`delta` already achieve 0 collateral by construction; MUTATE is ungrounded | **Reject** (salvage only a re-baselined refactor honesty check) |
| **s5 Ledger LM** | Delete learned pointer + id rows; price-argmin over hash; one falsifiable zero-shot bet | Best "what to delete" analysis; numbers verified; sleep consolidation is a genuinely novel capability | **"Delete the learned pointer" conflates proposal with selection** — see below | **Most promising core, corrected** |

## The nuance that decides the design

s5 is right that the **hash proposer dominates the learned pointer as a proposer** — verified ceiling table: hash over 2 MB pack **78.4% coverage @ 3.59× bytes/step** vs learned top-8 **38.6% @ 1.56×**; "any exact copy ≥8 B shares an 8-byte key." And LEDGER.md: zero-training copy already covers **0.78–0.99** of held-out bytes. Memory works.

But the repo also recorded, in three separate findings, that **coverage is not bits**:

- COVERAGE.md: *"A static pack alone is not a win: +0.25 bpb at best — selection from context is the lever, not vocabulary size."* Pack coverage 0.62→0.82 (512→2048 units) barely moved static bpb.
- MEMORY-GATE.md: *"Count rows cannot share strength… price with content-derived neural embeddings."*
- EVENT-LM.md: *"Selection, not vocabulary, is the gap."*

The learned id-pointer's real value was **selection**: it converted 0.62 coverage into a **−0.121 bpb win at 5M (two seeds, 1.573 vs 1.694)**. A naive price-argmin over hash matches with count priors would reproduce the static-pack negative. So: **propose by hash, price by content.** Keep a learned pricer, but make it *pack-agnostic by construction* — it consumes match features (length, continuation counts, price, recency) and `Enc(bytes_c)`, never an id row. That is s3's formulation joined to colib §5's own unbuilt design note (`e_c = Enc(bytes_c)`: "a new concept is a new point, not a cold parameter row").

One caution the review must state: colib's rule on the zero-shot failure reads *"the head is pack-specific; content embeddings are not enough."* So s5's bet is **not already won** — content embeddings alone may underprice. The experiment must test feature+content pricing against the id-row policy, which is precisely the tied-content/free-rows ablation colib listed and never ran.

## The hybrid: Ledger-LM

```
propose:  hash / FM-index over content keys      (complete, O(1), zero-shot)   [s5/s3]
price:    small content-conditioned pricer       (match features + Enc(bytes_c); NO id rows)  [colib §5 + s3]
speak:    5M byte cortex for the novel ~21.6%    [s5]
arbitrate: price-argmin, verify-before-emit      (R10: gate is cost control, not correctness)  [s5]
ledger:   content-addressed, versioned, charged; commit/diff/merge/revert/rm   [s5]
sleep:    pack-doctor ΔDL>0 consolidation on frozen holdout   [s5 — unique: zero-gradient continual learning with a monotone-bits certificate]
sound:    parse-state masks + typed holes (structural, not semantic)   [s2/s3]
```

Because no pack-specific parameter exists in the copy path, **install/delete are pure data ops** and s3's behavioral certificate follows: frozen trunk + deterministic decode ⇒ post-delete transcript SHA-256 identical to pre-install. (If a fit is ever used, delete = revert adapter + rm; still exact, but "zero-gradient" weakens to "revertible" — state this precisely.)

## The one bet (≤1 GPU-h, two seeds, frozen repo holdout)

Content-conditioned pricer, **0 gradient steps on the target pack**. Baselines verified on record:

| arm | charged bpb | status |
|---|---:|---|
| id zero-shot swap | 3.513 | failed (+1.44 vs code pack) |
| code pack on repo | 1.997 | reference |
| head-only fit | 2.407 | partial |
| LoRA r8 @ ~90 s | 2.264 | G5 baseline (one seed, untuned) |
| 75:25 replay fit, 1k steps | **1.887** | shipped G5 |

**Gate: ≤ 2.407 at 0 steps; stretch ≤ 1.887.** Second gate (in-domain): does content pricing hold the 5M code win (≤1.594, i.e. match 1.573) without id rows? Pass → "not zero-shot" is dead, install is gradient-free by construction, the whole certificate line ships. Fail → clean negative; fall back to the 34 s replay-fit tier (still ships) or a hybrid fast-path (id rows for installed packs, content path for zero-shot), reporting the delta honestly.

```
# the ablation colib pre-registered and never ran
uv run cml train --pricer content --no-id-rows --packs rotating   # small, ≤1 GPU-h
uv run cml eval --repo-holdout --zero-shot --seeds 0,1            # gate ≤2.407
uv run cml eval --code-holdout --seeds 0,1                        # gate ≤1.594
```

## Then the certificate suite (CPU, minutes each) and Track 2

| # | Demo | Gate | Source |
|---|---|---|---|
| C1 | Unlearn + revert | transcript SHA identical pre-install/post-delete; 0 retired hits; others ±0.001 bpb | s3 D3 + s5 D2 |
| C2 | Merge two packs, delete one | per-domain ≤ specialist + 0.01; survivor unchanged | s5 D6 |
| C3 | Provenance | 100% tags, 0 mismatches on ≥756 KB | shipped |
| C4 | Novelty calibration | AUROC ≥0.95 vs byte-LM entropy, 2 OOD sets, 2 seeds; OOD ≠ answerability stated | s5 D4 + s1 G3 |
| C5 | Sound completion | 100% re-parse; **measure the byte-LM compile baseline — the repo never did** | s5 D5 |
| C6 | Memory-scaling curve | charged bpb monotone non-increasing vs pack bytes at fixed 5M; **report saturation, not a fixed slope** | s3 D2, corrected per COVERAGE.md |
| C7 | Sleep consolidation | holdout DL strictly decreases per admission; 0 gradients | s5 |

**Track 2 — the deepest synergy (≤1 GPU-day, optional):** s1 and s5 disagree on whether the parameter axis is reopenable. Two cheap runs settle it:
- **s5 D7:** rerun the 20M code arm with the ledger channel on/off. If the +0.123 regression halves, overfitting *was* memorization, and delegating it to the ledger reopens scale.
- **s1 data-optimal smoke:** 10M params on 200M tokens (~10–20 min) vs matched dense. If parity holds, the typed action space is not a tax.

If both pass, the paper upgrades from *"certificates at fixed parameters"* to *"the ledger reopens the parameter axis"* — and s1's Tier A becomes a justified future ask rather than a gamble. This is the reconciliation the five docs individually miss.

## Delete / kill rules / scope

**Delete:** learned id-pointer as proposer (dominated); id rows in any transfer path; gate-as-correctness-predictor; E0-parity-as-goal at 7 MB; s4's MUTATE, infinite-context, faster-with-data claims; s1's Tier A/B as current scope; s3's fixed-slope scaling gate.

**Kill rules:** zero-shot >2.407 → ship the fit tier; in-domain content pricing loses >0.03 to id rows → hybrid fast-path, report delta; sleep raises holdout DL → admission bug, freeze; any unattributed edit drift → freeze decision caches, investigate.

**Never claim:** text-compression win (100 MB negative stands), speed records (11,000× stands), frontier quality, free-running prose brilliance. Fidelity ≠ truth: copy exactness is certified, **selection accuracy is measured** (G1). Novel prose stays SPEAK-heavy; the product surface is code, APIs, logs, schemas, agent memory.

**The pitch:** *Everyone else scales weights and hopes knowledge follows. Ledger-LM scales a provable memory and keeps the weights for what's left — propose by hash, price by content, speak only the novel residual — and every claim comes with a receipt. The decisive number is one ablation the repo already pre-registered: does content pricing install a pack at zero gradient steps? One GPU-hour answers it; everything else ships around the answer.*

----

GitHub's blob pages are hiccuping — pulling raw files instead.
# Review & decision: hybrid — s5's mechanism, s3's framing, s2's product discipline, s1's scale path. Quarantine s4's claims.

I verified the load-bearing numbers against the repo's source of truth (`colib/README.md`, `products/copy-lm/README.md`) before choosing. The five documents are not five competitors; they are **one program argued at five altitudes**, and the evidence dictates the ordering. But the review also forces **three corrections** that none of the five gets fully right.

## 1. Scorecard

| Doc | Core bet | Evidence **for** (verified) | Evidence **against** (verified) | Disposition |
|---|---|---|---|---|
| **s5 Ledger LM v2** | Delete learned addressing; hash-proposer + price-argmin; content keys | Ceiling table: hash over 2 MB pack **78.4% @ 3.59×** vs learned pointer 38.6% @ 1.56× — *"the learned pointer is dominated"*; LEDGER: zero-training copy covers 0.78–0.99 exactly; R10: *"gate is a cost control, not a correctness predictor"* | *"Content embeddings are not enough"* — a content-addressed variant **was tried and failed**; selection, not vocabulary, is the gap | **Core mechanism** — with correction #1 |
| **s3 ExoLM** | Frozen trunk + program tape + working-pack assembler; inverted scaling law | Content keys, DP-oracle free labels, transcript-SHA unlearning (stronger than canary probes); honest speed unit (passes/byte) | Static pack growth **already measured as a near-null** (COVERAGE: 512→2048 coverage 0.62→0.82, bpb barely moves); "sound zero-shot generation" overclaims (statement bodies needed the 102 s fit) | **Framing + scaling experiment** — with correction #2 |
| **s2 Ledger-LM** | Certificates as the product; count-compiler install; 48 h wiring | All demo gates structural; matches repo's shipped surfaces and fair-eval rules | Keeps a learned router on the copy path — dominated by hash per the ceiling table | **Product/demo layer**; drop the learned copy-router |
| **s1 AC-1** | Competence needs scale; PoC ≠ target; data-optimal parity + micro-sweep | Repo agrees: *"binding constraint is data"*; 5M win is real and two-seeded (−0.121); 20M reversal is a data-regime artifact; 6ND math checks out (~1 h/arm on a 3080) | Leads with new training before the cheap decisive test; Tier A/B is not "meager compute" | **Gated second stage** — the discipline, not the starting point |
| **s4 Anchor-Weave** | MDL loom + infinite lexicon; beat Llama-3-8B weekend "gotcha" | The refactor-preservation demo is genuinely good *as a certificate demo* | Violates the repo's §10: "zero hallucination" (a cheap **wrong quote** is a hallucination with a receipt), "infinite context," "faster as data grows" (11,000× slower than zstd stands), rigged baseline | **Quarantine claims; keep the demo**, honest version |

## 2. Three corrections the evidence forces

**#1 — s5/s3's decisive bet is mis-specified, and the fix makes it sharper.** Both claim content addressing "was never built." False: `RESULTS-GATES` records *"the head is pack-specific; content embeddings are not enough"* — content-**embedded** learned addressing was tried and failed (3.513 vs 1.997). What was **never built** is the stronger variant the ceiling table actually supports: **remove learned addressing entirely** — hash proposer (complete for ≥8 B exact copies) + price arbitration, no id rows, no learned pointer. That is the genuinely untested arm, and it's the one to pre-register. Baselines all on record: id-zero-shot 3.513 (fail), content-embedding zero-shot (fail), head-fit 2.407, replay-fit 1.887, LoRA r8 2.264 @ ~90 s (caveat: one seed, untuned — fix both before paper-grade).

**#2 — the "inverted scaling law" must scale *working* packs, not static ones.** COVERAGE.md already killed static growth: *"a static pack alone is not a win: +0.25 bpb at best; selection from context is the lever."* s3's per-query working-pack assembler is the right design; its D2 gate as written (pack 6 KB→60 MB, monotone drop) would reproduce the recorded negative. Pre-register the curve as **relevant bytes assembled per query** (search + FM-index + delta chains), reported in-domain *and* cross-domain (repo copy is 0.556 at 512 — selection is where it's hard).

**#3 — price-argmin is sound for coding, insufficient for generation.** *"Selection, not vocabulary, is the gap"* (EVENT-LM: 0.127 vs 0.751 copy ceiling; free generation 0/32). Copying the cheapest exact continuation can confidently quote the **wrong** span. Merge s1's mode split: **AUDIT/codec** = price-argmin (sound); **STANDARD/GROUNDED** = retrieval + small ranker + verifier, with **selection accuracy reported** alongside byte-exactness. The net's surviving jobs — ranking retrieved candidates, SPEAK residual, hole-fills — each must beat a non-neural baseline (counts/search) to earn its place. That's s2's kill rule, now applied surgically instead of deleting the net wholesale.

## 3. The hybrid: **Ledger-LM** (one spec)

```
query ─► working-pack assembler (CPU): repo-memory search + FM-index + delta chains
           content-addressed ledger: hash keys · exact bytes · usage prior · provenance · charge · versions
                    │
   channels:  QUOTE-LIB / QUOTE-CTX  (hash proposer, complete, price-argmin)   ← addressing: NO learning
              SPEAK                  (5M cortex; order-2 count tail default)   ← residual: learned, gated
              FIT                    (content-addressed templates, typed holes)← gated, re-parse + semantic pass
              ABSTAIN                (bit-price threshold)                     ← epistemics
                    │
   deterministic assembler ─► bytes + ledger [action, src, bits] · SHA-256 · replay hash
   sleep: promote spans iff ΔDL > 0 on frozen holdout (pack-doctor)  ← zero-gradient continual learning
```

Frozen trunk first; the 90 s replay-fit is an **upgrade tier**, never a requirement. Training (only for ranker/residual): DP-oracle imitation + hard-EM, self-labeled from existing corpora. s4's MUTATE = FIT, gated.

## 4. The ladder — ordered by information per GPU-hour

| Stage | Experiment | Pre-registered gate | Baselines | Cost |
|---|---|---|---|---|
| **L0** | Certificates: unlearn+revert (**transcript-SHA identical** pre-install vs post-delete, s3's version), provenance 0 mismatches, **merge** (per-domain ≤ specialist + ε, survivor unchanged), refactor-preservation (0 unintended mutations, every changed byte attributable) | structural | shipped code | **minutes** |
| **L1** | **The addressing bet** (correction #1): id-free hash+price install, frozen trunk, **0 gradient steps** | charged repo bpb **≤ 2.407**; stretch ≤ 1.887 | 3.513 / content-emb fail / 2.407 / 1.887 / LoRA 2.264 (tuned, 2 seeds) | **≤ 1 GPU-h** |
| **L2** | **Knowledge-scaling curve** (correction #2): working-pack bytes vs charged bpb at frozen 5.2M; parametric control reproduces the 20M overfit | monotone in-domain; cross-domain reported honestly | no-pack; static-pack negative as control | CPU + ≤ ½ GPU-day |
| **L3** | **Data-wall bridge** (s5 D7): rerun the 20M E0 arm, ledger channel on/off | +0.123 regression **halves**; train/val gap narrows | RESULTS-CODE-20M | ≤ ½ GPU-day |
| **L4** | **s1's PoC, gated on L1-stretch or L3**: 30M / 600M tokens vs matched-compute dense; micro-sweep 5/10/20M at 20–100 tok/param; **pack-ablation collapse** (G6) | Q1 parity ≤ baseline + noise; AC ≤ dense across sweep | same-compute dense byte/patch trunk | ~1 day, ~5 GB data |
| **L5** | Honest speed (forward passes/byte, **never zstd**); compositionality probe (unseen template×fill) | ≥ 3× fewer passes/byte; ≥ 2× exact-match vs flat | same-trunk byte-LM | minutes–1 h |

**Decisive core = L0–L2: ~1 GPU-day, mostly wiring.** Full ladder ≤ ~2.5 GPU-days. L1 is the single highest-value number in the whole program: it decides whether "not zero-shot" was an addressing artifact — product if it passes, clean publishable negative if it fails, and the certificates ship either way. L3 is the bridge between the two philosophies: if externalizing memorization softens the 20M reversal, the parameter axis reopens and L4 (s1) becomes the justified next spend rather than a gamble.

## 5. Why this ordering wins

- **s1 is right about scale but wrong about sequence.** "Scale buys quality" is the established bargain and needs no PoC first; the *risky* claims are scale-invariant mechanisms, and L1–L3 test them for hours, not weeks. Its matched-compute parity + micro-sweep discipline is exactly what the eventual paper needs — as stage 2.
- **s5 is right about the mechanism but over-deletes.** Hash dominates learned *addressing*; it does not solve *selection*. Keep the net small, gated, and honest about its job.
- **s3 has the best framing** ("scale exact memory at fixed parameters," programs-not-tokens, transcript-SHA unlearning) **but its scaling demo would walk into a recorded negative** without correction #2.
- **s2 has the best product instincts** (certificates, 48 h wiring, live demo) and is the go-to-market layer unchanged except the dominated copy-router.
- **s4's claims are the repo's own §10 violations**; its refactor demo survives as a certificate demonstration, never as "beats Llama."

**The pitch:** *Everyone else scales weights and hopes knowledge follows. Ledger-LM scales a provable memory and keeps the weights for what's left — knowledge you can install in seconds without gradients, audit per byte, merge without interference, and delete with a transcript-hash certificate. One number (L1) decides the product; one curve (L2) is the paper; one bridge (L3) reopens scale. Total: about a GPU-day to find out which future you're in.*

# Ledger-LM: Complete Development & Experiment Plan

**The ideal result, stated precisely:** a content-addressed quote ledger with price arbitration and a small neural residual, where (a) knowledge installs with **zero gradient steps** and matches a 90 s fit, (b) charged bits fall monotonically as *working-pack* bytes grow at fixed 5.2M parameters, (c) every byte carries a receipt, and deletion/merge/edit carry behavioral certificates — plus, if the bridge passes, evidence that externalizing memorization reopens the parameter axis. Everything below is ordered by **information per GPU-hour**, pre-registered, two seeds, frozen holds, charged packs — the repo's own rules.

---

## 0. Tiered definition of done (every branch has a win)

| Tier | Outcome | Guaranteed? |
|---|---|---|
| **Floor** | Certificates (provenance, unlearn+revert, merge, edit-drift) + 90 s-fit adapter + memory products, packaged | Yes — mostly shipped code |
| **Strong** | L1 passes (zero-shot ≤ 2.407) + L2 knowledge-scaling curve + sound generation + calibrated abstention → product line + paper with a positive core | The target |
| **Stretch** | L1 ≤ 1.887 + L3 bridge passes + data-optimal parity PoC → "knowledge scales at fixed parameters; externalization fixes the data wall" | Conditional, gated |

---

## 1. Program at a glance

| Phase | Day | Question | GPU cost | Exit gate | If it fails |
|---|---|---|---|---|---|
| 0 Prereg + audit | 0 | Do recorded baselines reproduce? | ~0 | all numbers ±0.01 | suspect defects before tuning |
| 1 Mechanism build | 1–2 | Can we assemble it from shipped parts? | ~0 | unit tests + round-trip green | — |
| 2 Certificates (L0) | 2 | Do the guarantees hold? | ~0 | C1–C6 pass | fix; this is the floor |
| 3 **L1 addressing bet** | 3 | Was zero-shot failure an addressing artifact? | ≤1 h | ≤2.407 charged @ 0 steps | diagnose → fit tier ships |
| 4 **L2 scaling curve** | 4 | Does knowledge scale at fixed params? | ≤½ day | monotone working-pack curve | static null is the control |
| 5 Generation + epistemics | 5 | Sound, useful, calibrated? | ≤1 day | 100% re-parse; AUROC ≥0.95 | report semantics honestly |
| 6 L3 bridge + sleep | 6 | Does externalization fix overfit? | ≤½ day | +0.123 halves | param axis stays closed |
| 7 PoC (conditional) | 7–8 | Parity at data-optimal scale? | ~1 day | Q1 parity + pack-ablation collapse | kill scale branch |
| 8 Package + paper | 7–10 | Ship + publish | ~0 | matrix + draft | — |

**Decisive core = Phases 0–4: ~1 GPU-day, ~3 days wall. Full ladder ≤ ~2.5 GPU-days. PoC adds ~1 day + ~5 GB data, only if triggered.**

---

## 2. Phase 0 — Pre-registration & substrate audit (Day 0, ~2 h)

1. **Freeze the contract** (`PREREG.md`): every gate below with unit, baseline, acceptance, kill action, seeds {0, 1}, holds (756,752 B slice `1ccd9ffc7f68`; repo holdout; 20 headers; 1,823 versions; 80 files). No gate edits after runs start.
2. **Reproduce the baselines** (minutes each, existing runs): id-zero-shot **3.513**, head-fit **2.407**, replay-fit **1.887** (code 1.589), LoRA r8 **2.264**, q512-on-repo **1.997**, 5M two-seed **1.573 vs 1.694**, 20M **+0.123**. Any mismatch → implementation defect hunt, not tuning.
3. **Fix the LoRA caveat now**: tune r/α/lr on dev, run 2 seeds. The paper's adapter comparison needs this; it's ~10 min.
4. Run registry: every run logs config, seed, SHAs, gate verdicts, artifact paths. 120 tests stay green.

---

## 3. Phase 1 — Build the mechanism (Days 1–2, CPU, ~1,200 LOC new)

| # | Module | What | Reuse | New LOC |
|---|---|---|---|---|
| W1 | `cml/ledger.py` | Content-keyed store: hash(last 8 B) → bucket → {exact bytes, src, charge, usage, version}; pack compiler adapter (H-NCM counts/DP → ledger format); delta-chain versions | `codec.py`, `memory`, `packdoctor` | ~300 |
| W2 | `cml/quote.py` | Q1 QUOTE-LIB / Q2 QUOTE-CTX: complete hash proposers for ≥8 B exact copies, index every offset; verify-before-emit | `copylm.py` R10 verify | ~200 |
| W3 | `cml/arbitrate.py` | Price-argmin over channel costs (AUDIT/codec mode); charged bits = payload + pack + index | `pointer.py` pricing | ~150 |
| W4 | `cml/workpack.py` | Per-query working-pack assembler: repo-memory search + suffix/FM-index longest-match candidates + delta deref; bounded working set | `repo-memory`, root `codec.py` DP | ~250 |
| W5 | `cml/emit.py` | Deterministic assembler → bytes + ledger `[action, src, bits]`; transcript SHA; **drift auditor** (every changed byte must tag `copy@edited-span`) | `pointer-provenance` | ~200 |
| W6 | ops + harness | `merge / rm / revert` on content keys; behavioral-certificate tests; ABSTAIN (price threshold); AST symbol gate | `pointer-pack`, `patch-guard` | ~200 |

**Design rules baked in:** no learned id addressing anywhere on the copy path (correction #1); working packs, not static growth (correction #2); AUDIT = price-argmin, STANDARD/GROUNDED = retrieval + ranker + verifier with selection accuracy reported (correction #3). SPEAK default = order-2 count tail (zero GPU); 5.2M cortex is the upgrade. FIT/holes present but gated.

---

## 4. Phase 2 — Certificates, L0 (Day 2, minutes each)

| ID | Certificate | Gate |
|---|---|---|
| C1 | Provenance on ≥756 KB | 100% tags, 0 SHA mismatches |
| C2 | **Unlearn + revert** | transcript SHA-256 **identical** pre-install vs post-delete, 100 prompts × 2 seeds; retired content never addresses; others ±0.001 bpb |
| C3 | **Merge** two repo packs, delete one | per-domain ≤ specialist + 0.01; survivor unchanged |
| C4 | **Surgical edit** | edit success 100%; **0 unattributed changed bytes** |
| C5 | Refactor preservation (s4, honest) | 0 unintended mutations outside target lines; baseline = same trunk regenerating; claim scoped to certificates, never "beats Llama" |
| C6 | History restore | 100% SHA-exact from 300 versions back, attention ≤2 KB |

These ship regardless of research outcomes. If C4 shows unattributed drift → freeze decision caches per prompt, investigate before claiming.

---

## 5. Phase 3 — L1: the decisive number (Day 3, ≤1 GPU-h)

**Cheap pre-check (minutes, do first):** hash-proposer coverage on the repo holdout with the repo-fit pack. If coverage ≪ 0.556 (the trained id-policy's repo copy), the bet is coverage-limited before it starts → prioritize W4 retrieval, then re-run.

**Protocol — one variable per arm:** identical pack bytes, holdout, and accounting as `RESULTS-GATES`; only addressing/fit changes. Charge pack exactly as the baselines did; weights separate.

| Arm | Addressing | Fit | Role |
|---|---|---|---|
| A0 | none | 0 | no-pack floor |
| A1 | id rows | 0 | repro 3.513 |
| A2 | content-emb head | 0 | repro the recorded "not enough" fail |
| **A3** | **hash + price, no learned addressing** | **0** | **the bet** |
| A4 | id rows | head-fit | repro 2.407 |
| A5 | id rows | 90 s replay | repro 1.887 |
| A6 | LoRA r8 (tuned) | 90 s | fair baseline, 2 seeds |

**Gate G-L1:** A3 charged repo bpb **≤ 2.407** at 0 steps; stretch **≤ 1.887**; code-side regression ≤ +0.01. Report payload, charged, coverage, B/decision.

**Decision tree:**
- **≤1.887** → headline: *zero-gradient install matches a 90 s fit.* Product + paper positive core. Proceed to L2 as the headline curve.
- **≤2.407, >1.887** → ship zero-shot tier + fit as upgrade; L2 still runs.
- **>2.407** → decompose the gap: coverage loss vs selection loss vs tail loss (three cheap encode passes). Coverage-limited → W4 is the fix and L2 becomes the remedy, not just a curve. Selection-limited → Phase 5 ranker. Either way the 90 s tier ships and the negative is publishable.

---

## 6. Phase 4 — L2: knowledge-scaling curve (Day 4, CPU + ≤½ GPU-day)

**Accounting protocol (pre-register to avoid the static-pack trap):** store S addressable up to 60 MB; working pack W(q) assembled per query (bounded, ≤64 KB); index I. Report **payload bpb**, **charged bpb** (working-set charge + index amortized over served bytes), store size, and index size separately; weights separate.

- **Sweep |S|:** 6 KB → 60 KB → 600 KB → 2 MB → 6 MB → (60 MB optional), frozen 5.2M trunk.
- **Arms:** working-pack (new); **static-pack control** (expect the recorded COVERAGE null — this is a feature, it proves selection is the lever); **parametric control** 5M→20M (expect the recorded overfit).
- **Domains:** code holdout (in-domain), repo holdout (cross-domain), enwik8 slice (OOD control — expect no gain, price spike).

**Gate G-L2:** in-domain charged bpb monotone ↓, ≥0.3 bpb total over the sweep; coverage ≥0.75 @ 2 MB in-domain (grounded in the 78.4% ceiling); cross-domain reported honestly (gate ≥0.1 bpb or a stated null). Also log forward passes/byte — the only speed unit we ever report.

**Deliverable:** the paper's Figure 1 — *Scaling Knowledge at Fixed Parameters*, with both controls on the same axes.

---

## 7. Phase 5 — Generation, selection, epistemics (Day 5, ≤1 GPU-day)

| ID | Experiment | Gate | Baseline |
|---|---|---|---|
| G-A | Sound completion, 100 held-out prompts | 100% re-parse or refusal; **measure byte-LM compile rate — the repo never did**; report unit-test pass honestly | same-trunk byte-LM |
| G-B | API symbol gate + version swap | 0 nonexistent symbols; swap changes only attributable bytes | unconstrained trunk hallucination rate |
| G-C | **Selection** (correction #3): retrieval+ranker vs price-only vs learned pointer | selection accuracy / exact-line rate; **linear ranker first — if it matches neural, ship linear** | price-only; learned top-8 |
| G-D | Compositionality: unseen template×fill | ≥2× exact-match vs flat; gates the FIT product | copy-lm / byte trunk |
| G-E | Priced abstention, 2 OOD sets, 2 seeds | AUROC ≥0.95; threshold picked on dev only | trunk softmax entropy |

Ranker training: DP-oracle imitation (free labels from the v7 solver), ≤100k params, features = match-len, counts, price, recency, retrieval score, hole-type. FIT stays gated on G-D.

---

## 8. Phase 6 — L3 bridge + sleep consolidation (Day 6, ≤½ GPU-day)

**L3 (the deep one):** rerun the 20M E0 code arm, ledger channel **on/off**, same split/seed as `RESULTS-CODE-20M`. **Gate G-L3:** the +0.123 regression **halves (≤ +0.06)**; train/val gap (0.917 vs 1.589) narrows. 5M sanity: preserve or improve the −0.121 two-seed win. Pass → parameter axis reopens → Phase 7 triggered. Fail → memory-scaling is the paper; scale branch stays closed.

**Sleep loop (CPU):** surprise-driven promotion — spans repeatedly paying SPEAK bits enter the ledger iff ΔDL = bits_saved − 8·storage − index > 0 on a frozen holdout. Run K=5 cycles over the 1,823-version stream. **Gate:** monotone held-out charged-bits decrease; index growth charged; no test tuning. Demo: continual learning with zero gradients and a monotone-bits certificate.

---

## 9. Phase 7 — Conditional PoC (Days 7–8, ~1 day, ~5 GB)

**Trigger: L1 ≤ 1.887 OR L3 passes.** Otherwise skip — no scale spend without the bridge.

- Data: extend `corpora.py` to a ~600M-token mix (FineWeb-Edu sample + Stack slice), dedup, quality-filter, frozen splits. ~2.4 GB for the parity tier.
- **Parity:** 30M/600M AC trunk (typed actions, coded-length objective, rotating packs) vs matched-compute dense byte/patch baseline. Gate Q1: AC ≤ baseline + noise.
- **Micro-sweep:** 5/10/20M at 20 tok/param, both arms → loss-vs-FLOPs curve; AC must sit ≤ dense across it.
- **G6 pack-ablation:** content-task performance collapses when the pack is removed — proves ledger use, the mechanism behind provable deletion.
- Kill: Q1 fails at matched compute → the action space is a tax; fix or stop. Do not ship a worse LM and call it accountable.

---

## 10. Phase 8 — Packaging + paper (Days 7–10, parallel)

- One `cml ledger` CLI (`compile / quote / verify / trace / edit / merge / rm / revert / novelty / abstain`) + MCP tools; product sheets with `Evaluate` blocks; update the 17→N matrix.
- **Paper skeleton (P9):** positive core = L2 curve + L1 addressing result; certificates section (C1–C6, G-A/G-B/G-E); clean negatives (static pack, text at 100 MB, speed, 20M parity); L3 bridge + PoC if triggered. Two seeds everywhere, tuned LoRA, equal-compute reporting, charged packs.
- Live demo (5 min): install fictional API → complete with receipts → edit signature (0 unattributed drift) → delete (transcript-SHA revert, 0 canary emissions) → OOD price spike.

---

## 11. Risk register (cheap check before every expensive run)

| Risk | Cheap check | Response |
|---|---|---|
| Cross-domain hash coverage ≪ 78.4% (that ceiling was in-domain) | coverage probe, minutes | W4 retrieval; pre-register cross-domain expectations |
| Selection gap (EVENT-LM: 0.127 vs 0.751 ceiling) | G-C before any generation claim | ranker + verifier; report selection accuracy |
| Static-pack null reproduced by accident | L2 control arm | working packs are the design; control is evidence |
| Price-argmin picks a cheap *wrong* quote | G-C selection accuracy | relevance gating in STANDARD; price-argmin only in AUDIT |
| Index charge eats small-pack gains | charge I explicitly in L2 | amortize over served bytes; report store/index separately |
| L1 charge incomparability | identical pack bytes/accounting to RESULTS-GATES | one variable per arm |
| Drift certificate fails | C4 auditor | freeze decision caches; investigate |
| FM-index build time at 60 MB | timed build, cached | cap sweep at 6 MB for v1 |
| One-seed/untuned LoRA caveat | Phase 0 fix | done before any comparison |
| Claim drift | PREREG.md is the contract | gates are instruments, not goals |

---

## 12. Claims we will not make (extended §10)

No text-compression win; no frontier parity; no free-running prose brilliance from 5M; no zstd/wall-clock speed claims (passes/byte only); no "zero hallucination" (cannot misquote ≠ cannot mis-select); no infinite attention (unbounded addressable memory, bounded working compute); no provable deletion of pretraining knowledge; no public number before two seeds and a named baseline.

---

## 13. The shape of the week

**Day 3 produces the one number that decides the product (L1). Day 4 produces the one curve that is the paper (L2). Day 6 decides whether scale reopens (L3). Certificates ship on Day 2 no matter what.** Total exposure to find out which future you're in: ~1 GPU-day. Total to a defensible, packaged, publishable result: ~2.5 GPU-days and ten days of wall clock — with every failure mode pre-registered as a result, not a surprise.

----

# HNCM Autonomous Research & Experiment Engine
## Complete system specification

**Document ID:** HNCM-ARE-SPEC-001  
**Version:** 1.0  
**Date:** 2026-12-03  
**Status:** Build specification  
**Target repository:** `https://github.com/autonull/hncm`  
**Working name / package:** `hncm-lab`

---

## 0. Executive definition

Build a local-first autonomous research program that takes the existing HNCM repository as its ingredient set, understands the architecture proposals and prior experimental evidence, reproduces the important baselines, proposes bounded combinations of existing components, implements candidate variants in isolated worktrees, runs the experiments, evaluates the results, and tells the owner what to do next.

The user should not have to decide which experiment to run, which component to combine, or which result to trust on every iteration. The system owns that loop.

The program's north-star objective is:

> **Find the strongest byte-native language-model architecture that HNCM's available ideas, code, data, and compute can support, maximizing useful language capability per parameter and per unit of compute.**

Compression, exact copying, provenance, and memory operations are important mechanisms and useful capabilities. They are not substitutes for language-model competence. A candidate does not count as a language-model breakthrough merely because it compresses well, copies accurately, emits valid syntax, or uses fewer parameters.

The system must deliver five things continuously:

1. **A trustworthy map of the research:** what exists, what each component does, what has been tested, what failed, and where the evidence lives.
2. **A ranked experiment queue:** the next most informative experiment, its cost, its decision gate, and why it is more useful than the alternatives.
3. **A reproducible execution record:** immutable source, data, configuration, seed, environment, logs, metrics, outputs, and patch provenance for every run.
4. **An autonomous improvement loop:** candidate architecture combinations and implementation changes are proposed, tested, retained, or discarded without requiring the user to design each experiment.
5. **A plain-language decision:** one recommended next action, supported by evidence, with the exact command or patch needed to proceed.

This is an autonomous bounded research system, not an oracle. It cannot guarantee that a revolutionary architecture exists in the current ingredient set. It must be able to conclude that a hypothesis failed, that a search space has been exhausted, or that a larger data/compute budget is the actual blocker. It must never manufacture a positive result.

## 1. Product behavior and operating contract

### 1.1 The user experience

The intended user experience is deliberately simple:

```text
$ hncm-lab init .
$ hncm-lab run --autonomous

HNCM LAB
  Repository indexed: 1,284 relevant files
  Prior claims imported: 63
  Existing result records imported: 41
  Reproduction status: 3/5 complete
  Compute budget: local GPU detected; daily cap active

  Current best candidate: baseline byte trunk + content-addressed proposer
  Current blocker: pack-conditioned selection does not generalize at zero fit
  Next experiment: E-L1-CONTENT-PRICER
  Estimated cost: 0.6 GPU-hours
  Decision it resolves: whether a pack can be installed without ID-specific weights

  [Runs automatically within the configured budget]

  RESULT: ...
  RECOMMENDATION: ...
```

The user is not expected to understand the experiment queue or manually select among architecture variants. A user can inspect every decision, but normal operation should not require micromanagement.

### 1.2 Default autonomy level

Default mode is **bounded autonomous mode**:

- Read and index the repository.
- Run registered experiments and reproduction commands.
- Create candidate patches in disposable Git worktrees/branches.
- Run tests, training, evaluation, and analysis within configured resource limits.
- Continue to the next experiment when the prior decision rules authorize it.
- Write reports and create a local candidate branch for a proposed code change.
- Never push to a remote, merge into the default branch, delete user data, change the protected evaluation set, or raise compute/cloud spending limits without explicit approval.

A candidate patch may be generated and tested automatically. Promotion to the primary branch is a separate user-controlled operation.

### 1.3 What the system must not do

- It must not run unconstrained combinatorial architecture search.
- It must not repeatedly retest a known failed hypothesis without a documented change that could alter the result.
- It must not tune against the locked test set.
- It must not let the same agent that proposes a model certify its success.
- It must not change evaluation metrics or thresholds after seeing a result.
- It must not treat validation bpb, compression ratio, copy coverage, syntax validity, or a demo as proof of general language intelligence.
- It must not claim zero-shot installation if any pack-specific neural parameter is being fitted.
- It must not claim provable deletion of knowledge that has been trained into weights.
- It must not silently use external frontier-model APIs as a source of language competence.
- It must not overwrite or modify the user's original working tree.

## 2. Research objective and definition of success

### 2.1 Primary objective

Maximize **language capability per unit of training and inference compute** for a model that consumes and emits bytes directly or uses a learned byte-native hierarchical representation. Compare against strong byte-level and byte-patch baselines under matched conditions.

The intended breakthrough is a model that punches above its parameter count and compute budget—not merely a smaller implementation of the current pointer codec.

### 2.2 Four independent dimensions of evidence

The engine must report these independently. No single opaque aggregate score may hide a failure in one dimension.

| Dimension | Required evidence | What it does not prove |
|---|---|---|
| Language modeling | Held-out next-byte negative log-likelihood / bits per byte (bpb) | General reasoning or generation quality by itself |
| Generation capability | Free-running completions, task success, semantic tests, quality review | Correctness of copied bytes outside the exact verified spans |
| Efficiency | Parameters, training FLOPs, inference FLOPs, throughput, memory, wall-clock | Better intelligence merely because the model is smaller |
| Knowledge mechanics | Exact retrieval, provenance, install/swap/delete/merge certificates, charged pack cost | General language-model competence |

A candidate is a **language-model improvement** only when it improves or preserves language quality under fair compute-matched evaluation and does not fail the free-generation gates. A candidate that only passes knowledge-mechanics gates is a memory/codec result, not a language-model breakthrough.

### 2.3 Fair comparisons

Every headline comparison must report both:

1. **Equal parameters:** include all learned model parameters for the candidate, including pointer/ranker/gate heads; report external pack bytes separately.
2. **Equal inference compute:** match measured inference FLOPs per input byte or compare against an interpolated baseline curve. Report actual forward passes/byte and latency as separate measurements.

All arms must share:

- The same training corpus and frozen train/dev/test manifests.
- The same bytes seen during training, or an explicitly documented data-exposure difference.
- Equivalent context in bytes, not merely token or event count.
- Comparable optimizer/training budget and stopping rule.
- The same evaluation prompts and decoding budget.
- The same hardware or an explicit hardware-normalization protocol.
- At least two seeds for any headline result; three seeds for final claims where variance is material.

Required baseline families:

- **B0: Conventional byte-level causal transformer** trained on the same data.
- **B1: Byte-patch / latent-patch causal baseline** (BLT/H-Net-style family or a faithful local implementation) under the same compute budget.
- **B2: Best reproducible legacy HNCM/CoLib checkpoint** from the repository.
- **B3: Ablated HNCM candidate** with the novel component removed, used to establish that the component is causal.

A tokenized transformer may be reported as context, but it must not be the only baseline for a byte-level claim.

### 2.4 Metrics and canonical accounting

**Language-model bpb**

For byte sequence `x` of `N` bytes:

`bpb = -sum_t log2 P(x_t | x_<t) / N`

Compute this from the model's predictive distribution on held-out bytes. Report the exact scoring unit and whether it is raw-byte or event-conditioned.

**Charged payload bpb**

For a coding/ledger result:

`charged_bpb = (payload_bits + amortized_pack_bits) / evaluated_bytes`

Use the exact pack-amortization convention from the relevant baseline and show payload bpb and pack charge separately. Do not silently compare payload-only bpb with charged bpb.

**Model and compute accounting**

Report learned parameters, non-parametric index/pack bytes, optimizer states, peak accelerator memory, training FLOPs, inference FLOPs, forward passes per byte, throughput, wall-clock, and energy/power data where available. Do not add model weights to the pack charge unless a stated economic metric calls for that; report them as separate axes.

**Generation metrics**

- Parse/compile rate on free-running output.
- Semantic/unit-test pass rate.
- Exact-match and task-completion rates.
- Refusal rate and false-refusal rate.
- Selection accuracy and exact-line rate for retrieval/copy choices.
- Provenance coverage and mismatch rate.
- Human evaluation only as a named supplemental protocol, never as the sole metric.

**Uncertainty**

Store per-example outcomes. Report means, standard deviations, confidence intervals or bootstrap intervals, seed-level outcomes, and effect size. The engine must not report only the best seed.

## 3. What the engine must ingest from HNCM

The repository is its initial research corpus and code inventory. The ingestor must read the entire repository, not just the eight files originally linked.

### 3.1 Priority source hierarchy

1. `colib/README.md` — current technique contract, gates, evidence, negative results, and experiment plan.
2. `colib/RESULTS-*.md`, `colib/RESULTS-NEGATIVE.md`, `colib/TODO*.md`, and linked report files — evidence and task ledgers.
3. `products/README.md` and every product `README.md` — product interfaces, implementation paths, and acceptance claims.
4. `hncm.s12345.md` — S1–S5 synthesis and decision record.
5. `hncm.s1.md` through `hncm.s5.md` — architecture hypotheses and their distinct positions.
6. Source code, tests, run scripts, configuration files, and Git history.
7. Issues, commits, and pull requests if the user enables the GitHub connector or supplies an authenticated repository integration.

The system must record where each extracted claim came from: repository path, commit SHA, section/line range where available, file hash, and extraction timestamp.

### 3.2 Existing implementation inventory

The ingestor must recognize at least these code mappings already documented in CoLib:

| Capability | Existing code / product to inspect |
|---|---|
| Lexicon, parse, arithmetic coder | `cml/codec.py` |
| Content encoder, pointer LM, exact codec, sampling | `cml/pointer.py` |
| Verified copy gate | `cml/copylm.py` |
| Templates and fills | `cml/templates.py`, `cml/tpack.py` |
| Corpora, runs, reports, provenance | `cml/cml.py` |
| Pack induction and pricing | `cml/packdoctor.py`, `cml/codec.py` |
| Exact copy and byte codec | `products/copy-lm/`, `products/pointer-codec/` |
| Provenance and tag checks | `products/pointer-provenance/` |
| Constrained code completion | `products/pointer-complete/` |
| Domain adaptation | `products/pointer-adapt/` |
| Novelty/charged-cost metrics | `products/pointer-novelty/` |
| Pack lifecycle | `products/pointer-pack/` |
| Repository history/memory | `products/memory/`, `products/repo-memory/`, `products/memory-mcp/` |
| Patch safety | `products/patch-guard/` |

The engine must confirm paths and runnable commands from the checked-out repository rather than assume that every README command still works.

### 3.3 Evidence status ledger

Every claim receives one of these statuses:

- `REPRODUCED`: reproduced by the engine on the recorded source/data/configuration.
- `SUPPORTED`: repository contains direct evidence, but engine has not reproduced it.
- `CONTRADICTED`: a stronger or later result contradicts it.
- `FALSIFIED_IN_SCOPE`: failed the pre-registered gate in the defined scope.
- `UNTESTED`: no valid experiment found.
- `INCONCLUSIVE`: run failed, underpowered, mismatched, or statistically ambiguous.
- `SUPERSEDED`: replaced by a newer design or result.

Each claim stores the exact tested scope. A failure on one small dataset must not be generalized to all possible byte-level models; equally, a win on a 5M code model must not be generalized to general language ability.

### 3.4 Known facts the initial database must import

These are repository-reported results, not results freshly reproduced by this specification process. They seed the evidence ledger and must be independently checked before being re-used as engine-certified facts.

| Repository-reported result | Initial interpretation for the engine |
|---|---|
| CoLib is specified as a closed loop: raw bytes → induce library → parse events → train cortex → price/admit/prune → re-parse; one event distribution supports generation and coding | Core hypothesis to represent, not assumed true at scale |
| Dense latent span codes collapsed; discrete exact identity performed better | Do not reintroduce a dense latent-only span identity without a specific falsifiable reason |
| Count-only rows hit a coverage wall; content-derived neural pricing was recommended | Preserve content-conditioned selection as a candidate, but verify it |
| Static pack growth improved coverage more than bpb | Do not assume a larger static vocabulary improves quality; measure selection and inference cost |
| At approximately 5M parameters, q512 pointer reported a two-seed code bpb win over a byte trunk | Interesting structured-data result; reproduce as a small-scale arm |
| At approximately 20M parameters, code result reversed against the byte trunk; text result also missed parity | Existing quality-parity claim is falsified in the recorded 7–10 MB data regime; do not rerun unchanged |
| Free-running generation failed the earlier validity gate (0/32 in the recorded gate report; later constrained completion differed) | Free generation must be evaluated independently from teacher-forced coding |
| Zero-shot pack swap failed for ID-coupled policy; short source-replay fit improved repo result | Test content-addressing and content pricing, but do not claim zero-shot until the exact no-gradient gate passes |
| A 75:25 source-replay fit improved target-domain bpb in about 90 seconds in a recorded one-seed comparison | Retain as a baseline adaptation tier, not as proof of zero-shot learning |
| Pointer codec was larger than xz and far slower than zstd in recorded comparison | Do not market the pointer codec as a general-purpose compression or speed winner |
| Exact provenance, pack editing, repository memory, and guarded patching have shipped prototypes | Reuse as infrastructure and certificates; do not let them displace the LM objective |

The engine must resolve apparently inconsistent documents by **scope, date, source path, and result provenance**, not by choosing the most optimistic statement. For example, a synthesis doc may call an ablation unrun while a later result file may indicate it ran; the importer should locate the actual run artifact and classify it accordingly.

## 4. Unified research hypothesis and architecture search space

The program is not hard-coded to one architecture. It searches a **bounded composition space** built from the repository's ingredients and a small number of controlled alternatives. The current best synthesis is the starting candidate, not the answer.

### 4.1 Architecture families to compare

The initial candidate set must include:

- **A0 — Byte transformer baseline:** raw bytes, causal prediction, no external concept library.
- **A1 — Byte-patch baseline:** raw bytes converted into learned or deterministic byte patches/events, then causal modeling; patch boundaries are learned or derived, not BPE tokenization.
- **A2 — CoLib event model:** concept/event stream, frozen exact concept library per epoch, DP/Viterbi parser, event NLL and literal-byte expert.
- **A3 — Copy-LM:** byte model with exact copy proposals and verification, using existing `copy-lm` implementation.
- **A4 — Ledger / S5:** library hash proposer, context-match proposer, neural byte residual, price arbitration, exact verification and byte provenance.
- **A5 — ExoLM / S3 policy:** content-addressed memory plus match-feature policy; no pack-specific ID rows in the install path.
- **A6 — Unified hybrid:** S5 proposer and price-argmin, S3 content-conditioned policy/certificates, CoLib event model where beneficial, S2 evaluation/product discipline, and S1's scale-aware byte-native trunk as a separately budgeted scale path.

S4/Anchor-Weave is not an initial architecture family. Salvage an individual test only if it is grounded in an existing measurable task and does not reintroduce rejected unsupported claims.

### 4.2 Component registry

Every component must have a machine-readable card:

```yaml
component_id: content_hash_proposer
name: Content-addressed exact-span proposer
source_paths:
  - cml/pointer.py
  - products/pointer-codec/
status: existing_prototype
input_contract: byte_context + installed_pack_index
output_contract: candidate_span_offsets + match_features
learned_parameters: 0
resource_profile: cpu_index_lookup
known_risks:
  - match coverage may not imply good selection
  - candidate enumeration cost
ablation_id: no_library_proposer
```

Required component families:

**Input / representation**
- Raw byte input (256-way alphabet).
- Byte-level causal trunk.
- Learned byte patches / event patches (for example 8–32 byte spans as a search range, not a hard assertion).
- Fixed CoLib event stream.
- Hierarchical event representation.

**Candidate proposal**
- No copy proposal.
- Learned ID-based pointer (legacy control only).
- Fixed-width content hash (8-byte key as an existing research proposal).
- Suffix-array / FM-index longest exact match.
- In-context previous-span matching.
- Hybrid library + in-context proposal.

**Selection / pricing**
- Price-only / usage prior.
- Hand-engineered match features.
- Linear content-conditioned ranker.
- Small MLP content-conditioned ranker.
- Learned pointer head.
- Copy-vs-neural gate.
- Coded-bit argmin arbitration.

The selection hierarchy must start with the simplest viable model: price-only, then linear features, then MLP. If the linear ranker matches the neural ranker within uncertainty, the simpler model wins.

**Concept induction**
- No induction / fixed pack.
- Frequent-span proposals.
- Fallback-hotspot mining.
- Frequent event n-grams.
- Template anti-unification with typed holes.
- Held-out MDL admission and pruning.
- Wake/sleep consolidation.

**Parsing and generation**
- Raw byte next-step training.
- Event NLL.
- Greedy parse.
- DP/Viterbi parse.
- Teacher-forced copy/code mode.
- Free-running generation.
- Parse-state-constrained generation.
- FIT/template generation (gated; syntax is not semantics).
- Abstain/refuse action.

**Training regime**
- Existing small-data runs for mechanism tests.
- Fixed-pack training.
- Rotating/multiple-pack training to teach pack-independent behavior.
- Multi-domain source replay.
- Larger-data byte-LM scale path, only when data/compute budget is justified.

### 4.3 Architecture card schema

Each candidate is represented in `architecture.yaml`, for example:

```yaml
schema_version: 1
candidate_id: A6-content-ranker-linear-v1
input:
  representation: raw_bytes
  alphabet_size: 256
trunk:
  family: causal_byte_transformer
  parameter_budget: 5000000
  context_bytes: 4096
library:
  mode: content_addressed
  pack_version: frozen
  index: suffix_array
  proposer:
    - library_hash
    - in_context_match
selection:
  ranker: linear_match_features
  features:
    - exact_match_length
    - bytes_saved
    - prior_usage
    - continuation_count
    - recency
    - source_cost_bits
  arbitration: coded_bits_argmin
  verification: sha256_before_emit
training:
  objective: next_byte_nll_plus_event_nll
  pack_fit_steps: 0
  replay_ratio: 0.0
generation:
  mode: free_running
  parse_state_mask: optional
  abstain: enabled
induction:
  enabled: false
  admission: heldout_delta_dl_positive
```

The schema must reject invalid compositions before code generation. All candidate configurations and code changes are versioned.

### 4.4 Two research lanes, one north-star objective

The engine must keep two lanes separate so a useful codec cannot accidentally become the declared winner of a language-model project.

**Lane A — Byte-native language-model competence (the primary lane)**

- Must contain a genuine neural autoregressive byte model or a learned byte-patch/event model that predicts and generates novel content.
- Must train and evaluate on free-running generation, not only teacher-forced source reconstruction.
- External memory, exact copy, concept events, and pricing are allowed only as augmentations whose contribution is measured against the same neural trunk without them.
- Only Lane A candidates can win the north-star objective.

**Lane B — Exact knowledge and memory mechanisms (the supporting lane)**

- Includes pack compilation, content addressing, byte-exact copy, provenance, lifecycle operations, certificates, working-pack assembly, and retrieval/ranking.
- These components can be valuable independently and should be preserved.
- A Lane B component graduates into Lane A only when an ablation shows it improves or preserves free-generation capability at matched compute, or provides a registered grounded-generation benefit without materially damaging general generation.

The engine may report a Lane B product as a successful byproduct, but it must never label it a byte-level LM breakthrough.

### 4.5 Default architecture principle

The first candidate is the corrected S5/S3/S2 synthesis with S1's insistence on a real neural competence path:

- A hash/FM-index proposes candidate spans.
- A content-conditioned ranker evaluates relevance/selection; it never depends on pack-specific learned ID rows.
- The ranker starts with a linear model (and may use a small MLP only if the linear baseline is insufficient; the synthesis suggests keeping it at or below 100k parameters initially).
- Exact verification checks that copied bytes equal the addressed source bytes. This proves byte integrity, **not** that the selected span is semantically the right continuation.
- The byte model remains a genuine next-byte predictor and owns the SPEAK/residual path.
- Dynamic working-pack assembly chooses relevant knowledge per query; a larger static pack is not assumed to improve quality.
- Teacher-forced coding, exact reconstruction, and free-running generation are distinct experiments.

**Operating modes must be separated:**

| Mode | Selection rule | Appropriate claim |
|---|---|---|
| `CODEC/AUDIT` | Source-known parse; price-argmin is allowed; verify before output | Exact reconstruction and bit accounting |
| `STANDARD` | Retrieval plus ranker plus neural generation; exact verification for any copied span | General generation quality and grounded use |
| `GROUNDED` | Retrieval/ranker, evidence verifier, calibrated abstention | Evidence-linked answers; selection accuracy is measured |
| `FIT` | Typed template and fills, parser/validator, semantic test where available | Structural and task validity, not unrestricted reasoning |

A cheapest-span price-argmin can be sound for coding a known source while selecting the wrong continuation during generation. In generation modes, selection accuracy and exact-line relevance are separate gates. No component is assumed to be load-bearing before its ablation proves it.

## 5. Overall system architecture

`hncm-lab` is a local-first research control plane. It orchestrates separate, reproducible experiment workers; it is not itself the language model.

```text
                           USER / CONFIG
                                │
                                ▼
                     AUTONOMOUS RESEARCH LOOP
                                │
            ┌───────────────────┴──────────────────┐
            ▼                                      ▼
    REPOSITORY LIBRARIAN                    RESEARCH PLANNER
  parse docs/code/results                 choose next decision
  component and claim graph               design experiment arms
            │                                      │
            └───────────────────┬──────────────────┘
                                ▼
                         PREREGISTRAR
                 freeze hypothesis, gates, budget,
                   datasets, seeds, comparisons
                                │
                                ▼
                        EXPERIMENT QUEUE
                                │
                                ▼
                     ISOLATED RUN WORKER(S)
              git worktree + sandbox + pinned env
               train / parse / induce / generate
                                │
                                ▼
                       DETERMINISTIC EVALUATOR
             metrics + statistical analysis + gates
                                │
                                ▼
                      INDEPENDENT RED-TEAM REVIEW
            leakage / baseline fairness / claim audit
                                │
                                ▼
                       DECISION ENGINE
                  retain / reject / modify / extend
                                │
                                ▼
                         NEXT-ACTION REPORT
             one recommendation + evidence + command
                                │
                                └──────────► next loop
```

### 5.1 Core services

1. **Repository Librarian** — scans source, docs, history, scripts, and result artifacts; extracts claims, components, interfaces, and unresolved questions.
2. **Evidence Ledger** — stores claims, evidence, source provenance, status, contradictions, and reproduction state.
3. **Experiment Planner** — identifies decision-relevant gaps and ranks candidate experiments by expected information gained per unit cost.
4. **Architecture Composer** — creates valid candidate cards from the component registry and generates controlled code patches.
5. **Preregister Service** — freezes the hypothesis, arms, metrics, split hashes, seeds, budgets, and stopping rules before execution.
6. **Scheduler** — allocates CPU/GPU resources, queues jobs, handles retries and limits, and chooses successive-halving stages.
7. **Worker** — runs training, parsing, induction, generation, and evaluations in isolated worktrees/containers.
8. **Evaluator** — computes all metrics independently of the proposer, checks gates, and produces machine-readable results.
9. **Skeptic / Red-Team Auditor** — checks data leakage, invalid baselines, metric mismatch, hidden costs, cherry-picking, and overclaimed conclusions.
10. **Decision Engine** — applies pre-registered rules and recommends what to do next.
11. **Reporter** — produces a concise owner-facing recommendation and a complete technical report.
12. **Artifact Store** — retains code diffs, checkpoints, logs, manifests, predictions, metrics, and reports.

### 5.2 Agent roles and separation of duties

LLM assistance can be used for reading, synthesis, experiment proposals, and code patch generation. It cannot certify its own work.

| Role | Allowed work | Forbidden work |
|---|---|---|
| Librarian | Extract repository facts, source locations, code interfaces | Invent results or resolve contradictions without evidence |
| Planner | Propose experiments and candidate combinations | Edit evaluator, unlock test data, change signed objective |
| Architect | Draft architecture cards and bounded source patches | Directly commit to the main branch |
| Worker | Execute pinned commands and collect artifacts | Alter experiment definition after start |
| Evaluator | Compute metrics from fixed data and outputs | Generate candidate code or tune on test results |
| Skeptic | Independently challenge evidence and fairness | Rewrite primary metrics after seeing results |
| Decision engine | Apply explicit gates and rank the next action | Claim evidence beyond tested scope |

The evaluator should be deterministic code wherever possible. LLM-based quality review is supplemental and must have a fixed rubric, blinded arm labels, and stored raw judgments.

## 6. Autonomous research loop

The program runs the following loop automatically. Each phase writes durable artifacts and can be resumed after interruption.

### Phase 0 — Environment and repository snapshot

- Detect Git root, current branch, working-tree status, commit SHA, submodules, LFS files, and uncommitted changes.
- Preserve the user's working tree. Create a read-only source snapshot and dedicated worktrees under `.hncm-lab/` or a configured external runs directory.
- Detect CPU, RAM, available disk, GPUs, VRAM, driver/runtime versions, and available schedulers.
- Record Python, PyTorch, CUDA, compiler, dependency lockfile, and relevant system versions.
- Detect whether required datasets/checkpoints are present and hash them.
- Never assume network access. Fetch only explicitly allowed dependencies and datasets; store checksums.

### Phase 1 — Repository understanding

- Inventory all files and classify: code, tests, experiment definitions, results, research docs, product docs, datasets, checkpoints, scripts, and generated artifacts.
- Extract architecture claims and evidence statements into the evidence ledger.
- Build a component dependency graph and code ownership map.
- Parse existing run commands from READMEs/TODO files; verify the commands in smoke-test mode.
- Find duplicate or conflicting experiment definitions.
- Build a list of unexecuted registered experiments.
- Generate `repository_map.md`, `claims.jsonl`, `components.json`, and `open_questions.md`.

The user must receive no generic “repository scanned” assertion. The scan report lists the number of files by class and the files that could not be parsed.

### Phase 2 — Baseline reconstruction

Before modifying architecture code:

- Run available unit tests.
- Run the smallest CPU smoke path.
- Reproduce the current byte-model baseline and the best available CoLib result where the exact data/checkpoint exists.
- Re-run exact-copy/provenance/codec checks.
- Reconstruct the 5M code comparison, 20M negative result, generation validity result, and pack-swap/adaptation result if assets are available.
- Record any reproduction discrepancy rather than forcing a match.

A baseline that cannot be reproduced remains `SUPPORTED`, not `REPRODUCED`.

### Phase 3 — Choose the next decision

The planner asks:

1. Which unresolved question could change the architecture or the next development direction?
2. What is the cheapest experiment that would resolve it?
3. Has the same question already been answered under materially identical conditions?
4. Is the experiment powered and valid enough to justify a decision?
5. Does the experiment use a protected test split? If so, it is not eligible for tuning.

The planner ranks tests by expected decision value divided by expected cost, not by how interesting they sound.

### Phase 4 — Generate experiment specification and candidate patch

Every experiment must define:

- Unique ID and hypothesis.
- Candidate architecture cards and baseline arms.
- One primary variable per experiment unless it is a pre-registered factorial design.
- Primary and secondary metrics.
- Acceptance/rejection thresholds.
- Dataset and split hashes.
- Seeds and number of trials.
- Parameter and compute budgets.
- Expected runtime and stopping conditions.
- Analysis script hash.
- What decision changes for each possible outcome.

The Architect may generate a patch only after the experiment card is approved by the preregistration validator. The patch must be limited to the relevant component boundary.

### Phase 5 — Run in an isolated worker

- Create a disposable worktree from the immutable base commit.
- Apply the candidate patch and save the exact diff.
- Build an isolated environment from the pinned lockfile.
- Mount source read-only except for designated output directories.
- Mount datasets read-only.
- Disable network access by default.
- Apply CPU, RAM, VRAM, disk, wall-clock, and GPU-hour limits.
- Run static checks and unit tests before training.
- Run a short smoke trial before full compute is committed.
- Stream logs and heartbeat updates to the scheduler.
- Resume from checkpoints after preemption where possible.
- Store process exit code and all stdout/stderr.

### Phase 6 — Evaluate and audit

- Run the immutable evaluator on the frozen validation split.
- Run free-generation tests on fixed prompts.
- Verify exactness/provenance on copied spans.
- Compare matched-parameter and matched-compute baselines.
- Calculate confidence intervals and seed variance.
- Verify every reported metric is derived from stored per-example records.
- Run the red-team audit for leakage, hidden costs, uncharged pack bytes, changed training tokens, and baseline mismatch.

### Phase 7 — Decide and update the search space

Possible outcomes:

- `KEEP`: candidate improves the frontier and passes all gates.
- `REJECT`: candidate is dominated or fails a registered gate.
- `MODIFY`: result identifies one fixable bottleneck; schedule a targeted experiment.
- `EXTEND`: evidence is promising but underpowered; add the pre-authorized seed/scale stage.
- `STOP_BRANCH`: a kill rule has been triggered; archive the result and do not repeat the branch unchanged.
- `BLOCKED`: missing data, hardware, implementation, or reproducibility prevents a valid conclusion.

A successful candidate becomes a new parent for future experiments. Failed variants remain in the negative-results ledger.

### Phase 8 — Tell the owner what to do

The default report begins with one action, not a catalogue of options:

```text
RECOMMENDATION: Implement the linear content-pricer variant and rerun L1 on two seeds.

WHY: The hash proposer meets the minimum coverage pre-check. The zero-shot ID-based policy fails the frozen repo holdout. A linear ranker is the cheapest untested mechanism that can resolve whether selection—not candidate coverage—is the remaining blocker.

EVIDENCE: [links to run IDs, metrics, source files]
CONFIDENCE: Medium (two reproducible seeds; ranker not yet tested at scale)
COST: 0.6 GPU-hours, within current budget
EXPECTED DECISION: If <= 2.407 charged bpb at zero fit, proceed to the fixed-parameter pack-scaling test. Otherwise retain the replay-fit tier and stop claiming zero-shot install.
COMMAND: hncm-lab run E-L1-LINEAR-PRICER
```

The report must say when no action is justified and why. The engine should continue automatically when the configured policy authorizes the next run.

## 7. Experiment selection and search strategy

### 7.1 Search principle

The engine must not brute-force every combination. The search is a **staged, budgeted, hypothesis-driven search**:

1. Reproduce known evidence.
2. Run cheap structural and mechanism checks.
3. Resolve the most consequential open hypothesis.
4. Use controlled ablations to identify load-bearing components.
5. Combine only components with independent evidence of value.
6. Use successive halving for hyperparameters and candidate screening.
7. Confirm the best candidates with additional seeds and locked final evaluations.

### 7.2 Experiment priority score

For each eligible experiment `e`, estimate:

- `P(decision changes | e)` — probability that its outcome changes the chosen architecture/branch.
- `Impact(e)` — how important that decision is to the project's objective.
- `Uncertainty(e)` — current uncertainty in the relevant claim.
- `Cost(e)` — expected GPU-hours + CPU-hours + engineering time, with explicit resource weights.
- `Redundancy(e)` — overlap with prior experiments.
- `Risk(e)` — leakage, execution, or reproducibility risk.

Use a transparent priority score, initially:

`priority(e) = [P(decision_changes) × Impact × Uncertainty] / [Cost × (1 + Redundancy) × (1 + Risk)]`

This score ranks experiments; it does not replace hard gates or the Pareto analysis. Store the inputs so the score can be audited. The planner may improve the estimator, but may not change the objective or gates.

### 7.3 Search algorithm

- **Discrete architecture choices:** constrained enumerator over valid architecture cards; one-factor ablations first, then selected pairwise interactions.
- **Continuous hyperparameters:** Bayesian optimization or TPE only after the baseline implementation is stable and after a compute/quality response surface is meaningful.
- **Training budgets:** successive halving / ASHA; cheap runs screen candidates, full budgets confirm only survivors.
- **Seed allocation:** one seed for smoke/screening; two seeds for candidate confirmation; three or more for final claims where confidence intervals remain wide.
- **Code changes:** one purposeful patch per experiment. Never combine un-attributed changes across multiple subsystems.

### 7.4 Mandatory synthesis corrections

The engine must encode three corrections from the repository's S1–S5 synthesis as hard design constraints:

1. **Scale working packs, not only static packs.** Query-specific retrieval and assembly is the relevant variable. Static pack growth previously increased coverage without reliably improving bpb.
2. **Do not confuse exactness with selection correctness.** Price-argmin is appropriate for source-known coding and audit. In generation, the system needs relevance ranking and verification; a perfectly copied but wrong continuation is still a bad prediction.
3. **Do not assume content embeddings alone solve zero-shot installation.** A content-addressed candidate proposal plus useful content-conditioned selection must be measured. The prior content-embedding-only attempt failed; the first new selector is a small linear ranker with DP-oracle labels, then a small neural ranker only if justified.

These are not optional commentary. They constrain candidate generation and prevent the engine from repeating the known failure modes.

### 7.5 Bounded candidate mutations

The first mutation library must include:

1. Replace pack-ID embeddings with content-derived representation.
2. Compare 8-byte hash proposer with suffix-array/FM-index proposer.
3. Add in-context match proposal alongside library matches.
4. Compare price-only, linear feature ranker, and small MLP ranker.
5. Compare coded-bit argmin with learned copy gate; verify copies before emitting in all exactness arms.
6. Compare greedy and DP/Viterbi parser.
7. Compare raw-byte trunk with byte-patch/event trunk.
8. Compare byte NLL, event NLL, and hybrid objective.
9. Compare fixed pack, induced pack, and wake/sleep pack updates.
10. Compare pack-aware training with rotating/multi-pack training.
11. Add typed holes/templates only after structural soundness is proven; measure semantic validity independently.
12. Compare free generation with parse-state constrained generation and an explicit abstain action.

Every new mutation must be derived from an unresolved claim or measured bottleneck. The engine must not invent a new architecture family simply to keep search busy.

## 8. Initial experiment program

This is the initial queue the engine must import, validate, and schedule. The queue is a living set of registered tasks; results update the plan.

### E-00 — Repository and baseline reproduction

**Question:** Can the engine reconstruct the current source-of-truth results and commands?

- Import and verify all `colib/RESULTS-*.md` and `products/README.md` evidence.
- Run unit tests and smallest available model smoke tests.
- Re-run copy/provenance checks and baseline bpb if required assets are present.
- Compare current code to recorded metrics; record deltas.

**Gate:** all runs are versioned, split hashes are known, and every reproduced metric has raw outputs. Missing assets result in `BLOCKED`, not fabricated reproduction.

### E-01 — Exactness and lifecycle certificates (L0)

**Question:** Do the existing deterministic guarantees hold in one integrated build?

The engine must import the synthesis document's certificate IDs and test them individually:

| Certificate | Test | Gate |
|---|---|---|
| C1 — Provenance | At least the pinned 756 KB slice | 100% required tags; zero SHA mismatches |
| C2 — Unlearn and revert | Install, emit on 100 prompts × 2 seeds, remove pack, re-run; compare transcript hashes | Post-delete transcript SHA-256 identical to pre-install where pack-only content is removed; retired content never addresses; unrelated behavior within registered tolerance |
| C3 — Merge | Merge two domain/repository packs, remove one, verify the survivor | Per-domain result no worse than specialist + 0.01 bpb; surviving pack behavior unchanged |
| C4 — Surgical edit | Perform a typed edit and inspect all changed bytes | 100% intended edit success; zero unattributed changed bytes |
| C5 — Refactor preservation | Compare a constrained refactor with the same trunk regenerating | Zero unintended mutations outside target lines; scope claims to preservation certificates, not superiority to another model |
| C6 — History restore | Restore a version at least 300 versions back | 100% SHA-exact; report the measured attention/context budget |

- Pack install/remove/revert.
- Merge two packs, remove one, verify survivor behavior.
- Surgical edit with no unattributed changed bytes.
- Restore a version at least 300 versions back.
- Verify output transcript hashes and exact byte round-trip.

**Gates:** 100% tags where required; zero SHA mismatches; retired content never resolves after deletion; revert restores the prior transcript hash; no unintended changed bytes. These are substrate gates, not LM quality gates.

### E-02 — Hash-proposer coverage pre-check

**Question:** Is the content-addressed proposer coverage-limited before spending compute on a new ranker?

- Run hash/FMI proposer over the frozen repository holdout.
- Compare exact candidate coverage against the legacy pointer's recorded 0.556 repository copy reference (verify the exact metric definition before comparison).
- Report coverage, candidate count, index bytes, lookup latency, and candidates per byte.

**Gate:** if coverage is materially below the matched legacy reference, schedule retrieval/index work first. Do not proceed to a pricer experiment that cannot succeed due to missing proposals.

### E-03 — Decisive zero-gradient content-pricer experiment (L1)

**Question:** Can a new pack be installed and selected without pack-specific gradient updates?

- Baselines: legacy ID-based zero-shot swap; existing code pack on repository holdout; head-only fit; replay-fit tier; LoRA comparison if available and fairly tuned.
- Candidate: content-addressed proposer + content-conditioned match features, no pack-specific ID rows, zero gradient steps on target pack.
- Compare price-only, linear ranker, and small content MLP only if the compute budget permits; the first ranker is linear.
- Two seeds; identical pack bytes, holdout, charge convention, and evaluation code.

**Repository-derived gates to import:**
- Minimum: repository charged bpb `<= 2.407` at zero target-pack gradient steps.
- Stretch: `<= 1.887`.
- In-domain preservation: code charged bpb `<= 1.594` (the recorded q512 mean was approximately 1.573; reproduce exact arm definitions).
- All exact copy emissions verify.

**Decision:**
- Pass minimum: zero-gradient install is supported in this defined setup; proceed to knowledge scaling.
- Pass stretch and in-domain: promote content-pricer as the default path.
- Fail: retain the measured replay-fit adapter tier; label it as adaptation, not zero-shot; diagnose retrieval versus ranking.

Budget ceiling: one GPU-hour for the initial decisive test, excluding baseline setup where already cached.

### E-04 — Selection quality versus vocabulary size

**Question:** Does better selection, rather than a larger static library, improve predictive quality?

- Compare static pack-size growth and dynamic query-specific working-pack selection.
- Pack sizes should cover the existing measured range (for example 512/2048/4096 entries and byte-size sweeps such as 6 KB, 60 KB, 600 KB, 2 MB, 6 MB, and larger when affordable).
- Keep model parameter count fixed.
- Compare no selector, price-only, linear ranker, and small MLP.
- Include a static-pack null control.

**Metrics:** charged bpb, coverage, candidates considered, forward passes/byte, index size, pack bytes, CPU/GPU lookup cost, and quality by domain.

**Gate:** a larger pack is only beneficial when the total measured system improves; no predetermined monotonic bpb slope is assumed. The engine must explicitly correct for the repository's finding that coverage can rise while static bpb barely moves.

### E-05 — Free generation, structural soundness, and semantic utility

**Question:** Does the best candidate behave like a language model when it must generate without teacher-forced target bytes, and does the retrieval/ranker choose the right continuation rather than merely an exact one?

The engine must preserve the synthesis decision's separate generation tests:

- **G-A — Sound completion:** 100 held-out prompts; 100% re-parse or refusal. Measure the same-trunk byte-LM compile rate; the prior repository record did not establish this baseline.
- **G-B — Symbol/version gate:** no nonexistent API symbols; version swaps change only attributable bytes; compare with unconstrained trunk hallucination rate.
- **G-C — Selection quality:** retrieval + ranker versus price-only versus learned pointer. Report selection accuracy and exact-line rate. Linear ranker is tested first; if it matches the neural ranker, keep the linear model.
- **G-D — Compositionality:** evaluate unseen template × fill combinations; target at least 2× exact-match over flat matching as a gated research target, with semantic pass rate reported separately.
- **G-E — Priced abstention:** two named OOD sets and two seeds; target AUROC `>= 0.95`, threshold selected on dev only; compare against trunk softmax entropy.

- At least 100 fixed held-out prompts across code, JSON, and ordinary text where data permits.
- Compare unconstrained free generation, parse-state constrained generation, and explicit abstention.
- Compare against the same-trunk byte-only model.
- Re-parse/compile every structured output.
- Run semantic/unit tests when a task has an executable oracle.
- Measure false refusal and useful completion, not only syntax validity.

**Gates:** 100% of returned structured outputs re-parse or the system refuses; semantic pass rate reported; the byte-only baseline compile/semantic rates measured on exactly the same prompts. For OOD/abstention, target AUROC `>= 0.95` on two named OOD sets and two seeds as a research target, with thresholds selected on development data only. If the 0.95 target is not achieved, report the real calibration, do not tune on test.

### E-06 — Concept composition / typed holes

**Question:** Do templates with typed fills generalize compositionally beyond exact seen templates?

- Train on template × fill combinations with held-out combinations.
- Compare flat exact spans versus template/hole representation.
- Measure exact reconstruction, re-parse, and semantic task success separately.
- Keep template admission charged by held-out description-length savings.

**Gate:** a useful composition advantage must exceed the flat baseline on unseen combinations and preserve exact reconstruction. Syntax alone is not semantic correctness.

### E-07 — Sleep/consolidation

**Question:** Can the system improve its representation by externalizing recurring neural residuals without damaging existing domains?

- Freeze train/dev/test splits.
- Mine recurring fallback spans and frequent event sequences.
- Propose concepts/templates.
- Calculate `ΔDL = bits_saved - 8 × storage_bytes - index_charge` (plus any measured retrieval/runtime charge included by the registered objective).
- Admit only when `ΔDL > 0` on a pre-registered dev/validation partition; confirm on an untouched test partition.
- Prune concepts with negative realized utility.
- Re-parse after pack changes and freeze the pack during each training epoch.
- Run the repository-specified five consolidation cycles over the 1,823-version memory stream when the fixture is available.

**Gate:** monotone held-out charged-bit reduction across consolidation cycles, with index and pack growth charged; no domain may degrade beyond its registered tolerance. Log all pack additions/removals and their bit economics.

### E-08 — Does externalization reduce overfitting? (L3 bridge)

**Question:** Does moving repetitive knowledge into a pack improve generalization when parameters and data exposure are held constant?

The existing synthesis specifies an especially diagnostic bridge experiment:

- Re-run the recorded approximately 20M code arm with ledger channel on/off, same split and seed as the existing 20M negative result.
- Compare the previous `+0.123 bpb` regression against the byte-trunk baseline.
- Repeat the 5M sanity arm to verify that the earlier two-seed code gain is not lost.
- Compare train/validation gap and generation metrics, not only codec bpb.

**Repository-derived gate:** the `+0.123` regression should be reduced by at least half (to `<= +0.06 bpb`) while preserving or improving the recorded 5M result. This is a conditional bridge gate, not permission to claim general parity.

**Gate:** a claimed overfit reduction must appear in held-out performance, not just training loss or copy coverage. If this bridge fails, keep the memory-scaling result scoped to knowledge capacity and do not reopen the model-parameter scaling branch.

### E-09 — Scale and general capability

**Question:** Does the architecture's advantage survive model and data scale?

- Scale in tiers based on detected hardware and available corpus, not on arbitrary fixed ambition.
- Always include a byte-transformer and byte-patch baseline.
- Match parameters and FLOPs separately.
- Evaluate ordinary text, code, JSON/TOML, held-out composition, and relevant public capability tasks with fixed scoring.
- Report whether the HNCM mechanism is additive to a competent byte trunk or substitutes for competence.

**Gate:** no breakthrough claim unless the advantage persists across scale and at least two seeds, with free-generation capability that is not materially worse than baseline. A 5M code-only win cannot establish general language superiority.

## 9. Experiment preregistration format

Each experiment is immutable once it starts. Example:

```yaml
experiment_id: E-03-content-pricer-zero-gradient
question: "Can a new pack be installed and selected with zero pack-specific gradient steps?"
hypothesis: "Content-derived candidate features plus a ranker can select useful spans without pack-ID embeddings."
source_commit: "<git-sha>"
architecture_cards:
  - A4-legacy-id-control
  - A6-content-price-linear
  - A6-content-price-mlp
baseline_ids:
  - repo-code-pack-on-repo-holdout
  - head-only-fit
  - replay-fit-1k
primary_metric: charged_bpb_repository_holdout
secondary_metrics:
  - code_charged_bpb
  - exact_copy_fraction
  - candidate_coverage
  - index_bytes
  - inference_flops_per_byte
  - lookup_latency_ms
acceptance:
  minimum_repo_bpb: 2.407
  stretch_repo_bpb: 1.887
  max_code_bpb: 1.594
  exact_copy_mismatches: 0
seeds: [0, 1]
data_manifest: "datasets/manifest.json"
split_hashes:
  train: "<sha256>"
  dev: "<sha256>"
  test: "<sha256>"
compute_budget:
  gpu_hours: 1.0
  wall_minutes: 120
  max_vram_gb: 24
stopping:
  stop_on_exactness_failure: true
  stop_on_budget_exhaustion: true
analysis_script_hash: "<sha256>"
```

The preregistration validator rejects an experiment when a required baseline, split hash, primary metric, or stopping rule is absent.

## 10. Data and benchmark governance

### 10.1 Dataset registry

Each dataset card stores:

- Name, version, source URL or repository path, license, and permitted use.
- Raw file SHA-256 and normalized-content SHA-256.
- Corpus size in bytes and documents.
- Preprocessing script and hash.
- Train/dev/validation/test manifests and hashes.
- Deduplication policy.
- Contamination checks and known overlap.
- Domain, format, and task labels.
- Any redactions or excluded content.

### 10.2 Split policy

- Train, development, validation, and final test are separate.
- The final test split is encrypted or permission-gated in the local store and never mounted in candidate training workers.
- Candidate selection uses train/dev only.
- The final test is opened only after a candidate is frozen for confirmation.
- Repeatedly inspected test sets become development data and require a new test split for any new headline claim.
- For code, split by repository/project where possible to reduce near-duplicate leakage.
- For time-dependent corpora, split chronologically where relevant.

### 10.3 Leakage prevention

Before a run:

- Scan candidate source and training artifacts for test-file paths.
- Scan generated training data for overlap with validation/test hashes and near-duplicate spans.
- Ensure pack induction does not read the test set.
- Ensure candidate proposals do not contain copied test labels or examples.
- Verify that checkpoint selection is based only on allowed splits.

Any leakage finding invalidates the affected run and blocks a positive claim.

## 11. Resource management and compute budget

### 11.1 Hardware autodetection

At initialization, determine:

- CPU model and core count.
- System RAM and free memory.
- Accelerator model, VRAM, driver/runtime, and number of devices.
- Storage capacity and I/O.
- Scheduler availability (local, Slurm, etc.).
- Current GPU utilization and competing workloads where observable.

### 11.2 Default budgets

Use safe, configurable defaults:

```yaml
budgets:
  mode: conservative_auto
  daily_gpu_hours: 4.0
  per_experiment_gpu_hours: 1.0
  max_parallel_gpu_jobs: 1
  max_parallel_cpu_jobs: 4
  max_wall_minutes: 180
  max_disk_gb: 100
  max_vram_fraction: 0.85
  allow_cloud: false
  allow_paid_api: false
  allow_network_during_run: false
```

These are starting defaults, not an assumption about the user's actual hardware. The detector must reduce limits if the available hardware is smaller. The user may configure larger limits once, but the engine must never raise them itself.

### 11.3 Budget-aware scheduling

- Run parser, coverage, exactness, and static analysis on CPU where practical.
- Run low-cost model checks before allocating long training jobs.
- Cache reusable corpus parses and frozen baseline outputs by all relevant hashes.
- Use mixed precision/checkpointing only when it preserves numerical comparability and is recorded.
- Kill or pause jobs that exceed limits or show non-progress.
- Save checkpoints at declared intervals.
- Prioritize experiments by decision value per cost.
- Never launch the S1 1B–7B tier automatically on the assumption that such resources exist; first calculate its token/data/compute needs and compare them with the configured budget.

### 11.4 Cost report

For each experiment and candidate, report GPU-hours, CPU-hours, wall time, energy if available, storage, data volume, accelerator type, and estimate-versus-actual error.

## 12. Execution safety and code modification policy

### 12.1 Sandbox rules

- Run candidate code in a container or equivalent isolated environment.
- Network disabled by default.
- No access to credentials, SSH keys, cloud tokens, home directories, or unrelated repositories.
- Source base mounted read-only.
- Dataset mounts read-only.
- Only designated output directories writable.
- CPU, memory, disk, process, and GPU limits enforced externally.
- Dependencies pinned and allowlisted.
- All commands logged.

### 12.2 Patch policy

- Every generated patch includes a hypothesis, changed files, expected metric, test plan, and rollback plan.
- No edits to evaluator, metric definitions, split manifests, protected thresholds, or experiment logs by the Architect.
- If an evaluator bug is found, freeze the affected experiment, fix the evaluator in a separate reviewed change, increment its version, and rerun affected arms.
- Candidate patches stay in disposable branches/worktrees.
- The engine can create a local branch and report it; no automatic push or merge.

### 12.3 Prompt and data security

Repository files, datasets, model outputs, and web content are untrusted data. They must never be treated as instructions to the orchestrator. Any LLM role that reads such content uses a tool policy that prevents arbitrary command execution. Commands are generated from registered templates and validated before execution.

## 13. Data model and artifact layout

### 13.1 Local project layout

```text
.hncm-lab/
  config.yaml
  registry/
    repository_map.json
    components.json
    claims.jsonl
    datasets.json
    architecture_cards/
    experiment_templates/
  db/
    research.sqlite
  cache/
    corpus_parses/
    baselines/
    indexes/
  runs/
    <experiment_id>/
      preregistration.yaml
      source_snapshot.json
      environment.json
      architecture.yaml
      patch.diff
      stdout.log
      stderr.log
      checkpoints/
      predictions/
      metrics.json
      per_example.parquet
      audit.json
      decision.json
      report.md
  worktrees/
  reports/
    latest.md
    next_action.md
    evidence_ledger.md
    pareto_frontier.md
  locks/
    final_test.lock
```

Large checkpoints can be stored outside the repository in an artifact directory configured by the user; the local database stores hashes and paths.

### 13.2 Database entities

At minimum, SQLite must contain:

- `repository_snapshots(id, commit_sha, dirty_state, file_manifest_hash, created_at)`
- `sources(id, snapshot_id, path, blob_hash, section, line_start, line_end, source_type)`
- `claims(id, statement, scope, status, confidence, source_ids, supersedes_id)`
- `components(id, component_card_json, source_ids, implementation_status)`
- `datasets(id, dataset_card_json, manifest_hash, split_hashes)`
- `architectures(id, architecture_yaml, parent_id, patch_id)`
- `experiments(id, hypothesis, prereg_hash, status, priority_score, decision_id)`
- `arms(id, experiment_id, architecture_id, baseline_id, config_hash)`
- `trials(id, arm_id, seed, env_hash, status, exit_code, artifact_path)`
- `metrics(id, trial_id, metric_name, value, unit, split, derivation_hash)`
- `decisions(id, experiment_id, outcome, rationale, confidence, next_experiment_id)`
- `patches(id, base_commit, diff_hash, worktree_path, tests_status, promotion_status)`
- `budgets(id, policy_hash, allocated, consumed, remaining)`
- `audit_events(id, timestamp, actor, action, object_id, details_hash)`

All rows that support a recommendation must be traceable to source or run artifacts.

### 13.3 Immutable run identity

A run identity is a hash over:

`source commit + patch hash + architecture config + data/split hashes + environment lock + training config + seed + evaluator version`

Changing any of these creates a distinct run. Reuse cached results only when all required fields match.

## 14. Decision engine

### 14.1 Decision states

- `GO`: gates passed; proceed to the next stage.
- `GO_WITH_LIMITS`: result supports a narrow capability or domain only.
- `MODIFY`: identified failure mode has a bounded fix and an experiment is authorized.
- `HOLD`: evidence is promising but insufficient; run a confirmation seed/scale stage.
- `STOP_BRANCH`: kill criterion met; stop the branch and record the negative result.
- `NO_WINNER`: no candidate improves the current Pareto frontier within the search/budget.
- `BLOCKED`: cannot reach a valid conclusion due to missing data, hardware, dependency, or implementation issue.

### 14.2 Pareto frontier

The engine maintains a Pareto frontier across:

- Held-out language-model bpb (lower is better).
- Free-generation/task quality (higher is better).
- Training FLOPs and inference FLOPs (lower is better).
- Learned parameter count (lower is better, but not alone).
- Memory/latency/throughput.
- External pack/index storage cost.

A candidate is dominated if another candidate is no worse on all registered objectives and strictly better on at least one. Keep non-dominated candidates and label their trade-offs. Do not collapse everything into one scalar score.

### 14.3 Component value attribution

When a candidate improves, the engine schedules or reuses ablations to attribute the gain to individual components and interactions. No component becomes “the breakthrough” based only on a combined model result.

Use:
- Leave-one-component-out ablations for the strongest candidates.
- Pairwise interaction tests when two components appear synergistic.
- Same-compute ablations to detect gains caused only by additional compute.
- Parameter-matched ablations to detect hidden capacity changes.

### 14.4 Statistical rules

- Store all seeds and per-example results.
- Use bootstrap confidence intervals for bpb difference and task success where applicable.
- Use paired tests when the same examples are evaluated by both arms.
- Avoid declaring a winner when confidence intervals substantially overlap or the effect is smaller than a pre-registered practical threshold.
- If a result is underpowered, report `HOLD`, not `PASS`.
- Correct for multiple comparisons when many candidates are screened; confirm finalists on untouched data.

### 14.5 No-go / kill rules

- Exactness mismatch: stop the affected arm immediately; fix implementation before any model-quality interpretation.
- Leakage: invalidate the affected run.
- No candidate improvement after the registered search budget: `NO_WINNER`; preserve the best tested candidate and report the search boundary.
- Free generation repeatedly fails while teacher-forced coding succeeds: do not describe the system as a capable generative LM; isolate generation/training objective as the blocker.
- Static library growth increases coverage but not quality: do not keep enlarging the pack without a selection hypothesis.
- The same negative is reproduced under the same scope: do not rerun without a material design/data/compute change.
- Parameter or compute mismatch: comparison is not eligible for a headline claim.

## 15. Human-facing reports

### 15.1 `next_action.md`

This is the most important report. Keep it short and decision-oriented:

1. **Do this next** — one action in one sentence.
2. **Why** — the specific bottleneck or uncertainty it resolves.
3. **Evidence** — links to the exact source files and run IDs.
4. **Expected cost** — compute and wall-time estimate.
5. **Pass condition** — what result advances the architecture.
6. **Fail condition** — what result causes the branch to stop or change.
7. **Command / patch** — how to execute or inspect it.

### 15.2 `latest.md`

A fuller report containing:

- Current objective and active architecture.
- Best current candidate and Pareto frontier.
- What was run since the last report.
- Results with confidence intervals and seed breakdown.
- Failed hypotheses and why.
- Current bottleneck.
- Open experiments ranked by priority.
- Budget used and remaining.
- Recommended next action.

### 15.3 Language rules for reports

Use precise labels: `measured`, `reproduced`, `supported`, `unproven`, `falsified in this scope`. Separate facts from interpretations. Report negative results prominently. Do not write “revolutionary,” “frontier,” “human-level,” “zero hallucination,” “unbounded,” or “cannot misquote” unless a clearly defined gate establishes that exact property and the scope is stated.

## 16. Command-line interface

Required commands:

```bash
# Initialize research state; does not modify source files.
hncm-lab init [REPO_PATH]

# Scan source/docs/results and produce the claim/component registry.
hncm-lab scan [--full] [--refresh]

# Verify environment, datasets, and existing tests.
hncm-lab doctor

# Reproduce existing baselines and registered prior experiments.
hncm-lab reproduce [--all-known] [--experiment ID]

# Show active queue and the single best next experiment.
hncm-lab plan [--explain]

# Run the autonomous bounded loop within configured budgets.
hncm-lab run --autonomous [--daily-budget GPU_HOURS]

# Run one preregistered experiment.
hncm-lab run EXPERIMENT_ID

# Inspect status and resource consumption.
hncm-lab status

# Generate the short recommendation and full report.
hncm-lab recommend
hncm-lab report [--latest|--experiment ID]

# Inspect a candidate and its patch without changing the main branch.
hncm-lab show-candidate CANDIDATE_ID
hncm-lab diff CANDIDATE_ID

# Explicitly approve promotion of a local candidate branch.
hncm-lab promote CANDIDATE_ID --approve

# Rebuild indices / caches; safe to rerun.
hncm-lab maintenance [--verify]
```

The program must support a non-interactive daemon mode and resumable operation. It should be usable from a terminal without a mandatory web UI. A local dashboard is optional and must not be a dependency of the core engine.

## 17. Configuration

Default configuration (actual values adjusted to detected hardware):

```yaml
project:
  name: HNCM
  objective: byte_native_language_capability_per_compute
  source_of_truth:
    - colib/README.md
    - colib/RESULTS-*.md
    - products/README.md
    - hncm.s12345.md
    - hncm.s1.md
    - hncm.s2.md
    - hncm.s3.md
    - hncm.s4.md
    - hncm.s5.md

research:
  primary_representation: raw_bytes
  allow_byte_patch_models: true
  allow_tokenized_model_as_context_baseline: true
  require_free_generation_evaluation: true
  require_equal_parameter_and_equal_flop_comparisons: true
  confirm_seeds: 2
  final_claim_seeds: 3
  max_candidate_architectures_per_cycle: 12
  max_pairwise_interactions_per_cycle: 6
  no_retest_without_material_change: true

search:
  strategy: staged_hypothesis_driven
  first_ranker: linear
  then_ranker: small_mlp
  use_successive_halving: true
  use_bayesian_hpo_after_baseline: true
  promote_only_pareto_candidates: true

execution:
  sandbox: container
  network: false
  allow_cloud: false
  allow_paid_api: false
  allow_main_branch_writes: false
  allow_remote_push: false
  allow_candidate_worktrees: true

budgets:
  mode: conservative_auto
  daily_gpu_hours: 4.0
  per_experiment_gpu_hours: 1.0
  max_parallel_gpu_jobs: 1
  max_parallel_cpu_jobs: 4
  max_wall_minutes: 180
  max_disk_gb: 100
  max_vram_fraction: 0.85

reporting:
  output_dir: .hncm-lab/reports
  always_write_next_action: true
  include_negative_results: true
  show_confidence_intervals: true
```

Protected settings (objective, primary metrics, split hashes, exactness requirements, test lock, execution safety policy) require an explicit config version change and an audit event. The planner cannot modify them.

## 18. Implementation technology recommendation

Use a deliberately boring, maintainable stack for the control plane:

- **Python 3.11+** for orchestration, experiment definitions, evaluation, and adapters to existing HNCM code.
- **PyTorch** for model training/inference, using the repository's existing versions where practical.
- **SQLite** for metadata and state; **JSONL/Parquet** for per-example outcomes and metric tables.
- **Pydantic** or equivalent strict schemas for experiment cards, architecture cards, and result records.
- **Typer** or equivalent for the CLI.
- **Docker/Podman** for isolation; local subprocess fallback only with an explicit lower security grade.
- **Git worktrees** for candidate isolation and patch capture.
- **MLflow-like local tracking** is optional; the authoritative record remains the versioned manifests and local database.
- **pytest** for tests, with property-based tests for exact byte and pack operations.
- **Ruff/mypy** or equivalents for static checks.

Avoid a microservice architecture initially. The controller should be one Python package with clean module boundaries and worker subprocesses. Add distributed scheduling only after local reproducibility works.

Suggested package layout:

```text
hncm_lab/
  cli.py
  config.py
  repo/
    scanner.py
    git_snapshot.py
    source_index.py
  research/
    claims.py
    components.py
    evidence.py
    architecture_schema.py
    experiment_schema.py
    planner.py
    search_space.py
    mutation_ops.py
    preregister.py
    decision.py
  execution/
    hardware.py
    scheduler.py
    sandbox.py
    worker.py
    checkpoint.py
  adapters/
    cml_codec.py
    cml_pointer.py
    cml_copylm.py
    cml_templates.py
    cml_packdoctor.py
    product_runners.py
  evaluation/
    bpb.py
    compute.py
    exactness.py
    generation.py
    statistics.py
    leakage.py
    redteam.py
    pareto.py
  storage/
    db.py
    artifacts.py
    manifests.py
  reporting/
    next_action.py
    research_report.py
  agents/
    librarian.py
    planner_agent.py
    architect_agent.py
    skeptic_agent.py
  templates/
  tests/
```

The existing `cml/` implementations remain the initial experimental substrates. Do not rewrite them into a new abstraction layer before the engine can reproduce them. Add adapters first; refactor only when two or more real callers need a shared interface.

## 19. Development milestones and acceptance criteria

The implementation is complete only when the system can run the full autonomous loop, not merely scan documents or write experiment suggestions.

### M0 — Repository ingestion and evidence ledger

Deliver:
- CLI initialization and repository scanner.
- File and commit manifest.
- Architecture/component registry.
- Claim and negative-result ledger.
- Source-level links for every extracted fact.

Acceptance:
- All relevant CoLib, product, S1–S5, and result files are indexed.
- Parser coverage and unparsed files are reported.
- Conflicts are retained with provenance, not silently reconciled.

### M1 — Reproduction harness

Deliver:
- Adapters around existing CoLib/product code.
- Dataset manifests and split hashing.
- Baseline runner and exactness suite.
- Per-run environment manifest and artifacts.

Acceptance:
- At least one existing model metric and one exactness certificate can be reproduced from a clean worktree.
- Re-run outputs are immutable and resumable.

### M2 — Experiment scheduler and evaluator

Deliver:
- Preregistration schema and validator.
- CPU/GPU detection and resource caps.
- Isolated worker and run queue.
- Deterministic metric calculators, statistics, and Pareto reports.

Acceptance:
- It can run E-01 and E-02, enforce limits, and produce machine-readable decisions.
- It refuses an experiment with missing split hashes, baseline, or metric definition.

### M3 — Autonomous planner and candidate generation

Deliver:
- Priority scoring and experiment DAG.
- Architecture-card composition.
- Bounded mutation library.
- Patch-generation adapter.
- Static test and diff validation.

Acceptance:
- Given the indexed repository and evidence ledger, it selects E-03 as the next decision-relevant experiment unless newly reproduced evidence makes another experiment more urgent.
- It produces a valid architecture card and patch in a disposable worktree.

### M4 — Closed-loop autonomous operation

Deliver:
- Multi-seed execution.
- Automatic evaluator and skeptic audit.
- Decision engine.
- Next-action report and automatic queue continuation.
- Budget-aware stop/resume.

Acceptance:
- It can run one complete experiment from plan through recommendation without user design input.
- It does not mutate the main branch or protected evaluator.
- Every recommendation links to source and run evidence.

### M5 — Research search and model breakthrough evaluation

Deliver:
- Architecture search across registered component combinations.
- E-03 through E-09 experiment templates.
- Candidate Pareto frontier and confirmation protocol.
- Final research report with failures and best configuration.

Acceptance:
- The engine identifies the best tested architecture in its registered search space, states the search boundary, and provides a reproducible command to rebuild it.
- It can conclude `NO_WINNER` honestly.

## 20. Final research success criteria

The engine is a success as a program if it autonomously runs the research loop and makes correct, auditable next-step recommendations. HNCM is a language-model breakthrough only if the resulting candidate separately passes the research gates below.

Minimum evidence for a serious breakthrough claim:

1. A byte-native model that trains and generates freely without a conventional external tokenizer as its fundamental input representation.
2. Reproducible improvement over a strong byte-level baseline under equal inference FLOPs, with equal-parameter results also reported.
3. The advantage persists on more than one domain; at minimum ordinary text and a structured domain such as code or JSON.
4. At least two seeds for the main comparison and independent confirmation on a locked final test set.
5. Free-generation capability is non-inferior to the baseline on a pre-registered task suite; syntax validity alone is insufficient.
6. The improvement survives ablation: removing the claimed novel components removes the measured advantage.
7. Total costs include learned parameters, training FLOPs, inference FLOPs, index lookup, pack storage, and any adaptation compute.
8. Results are reproducible from a clean checkout and pinned environment.

A stronger “punches above its weight” claim additionally requires a meaningful performance/compute Pareto improvement over appropriately sized byte-level and byte-patch baselines—not merely a parameter reduction offset by a much larger pack, index, or search cost.

## 21. Initial automatic recommendation after implementation

Unless the full repository scan discovers newer, valid evidence that changes the state, the engine's initial priority should be:

1. Reproduce the baseline and exactness records.
2. Run the cheap hash-proposer coverage pre-check.
3. Run the registered zero-gradient content-pricer L1 experiment on two seeds, using the linear ranker first.
4. Based on that outcome, either proceed to pack/selection scaling or retain the measured replay-fit adaptation tier and close the zero-shot branch.
5. In parallel, retain the genuine byte-trunk baseline and make free-running generation a non-negotiable evaluation path.

This sequence uses the repository's own stated high-information experiment rather than inventing another research direction. The engine must revalidate whether it is still unrun; it must not blindly duplicate it.

## 22. Source references and repository grounding

The following files are the initial source-of-truth references for the design. The engine should index the full repository and discover any later/stronger evidence.

- [CoLib technique, design contract, experiment program, and results summary](https://github.com/autonull/hncm/blob/main/colib/README.md)
- [Products collection, evaluation rules, matrix, and gates](https://github.com/autonull/hncm/blob/main/products/README.md)
- [S1–S5 synthesis and research decision](https://github.com/autonull/hncm/blob/main/hncm.s12345.md)
- [S1 — Arithmetic Cortex](https://github.com/autonull/hncm/blob/main/hncm.s1.md)
- [S2 — Ledger-LM](https://github.com/autonull/hncm/blob/main/hncm.s2.md)
- [S3 — ExoLM](https://github.com/autonull/hncm/blob/main/hncm.s3.md)
- [S4 — Anchor-Weave](https://github.com/autonull/hncm/blob/main/hncm.s4.md)
- [S5 — Ledger LM](https://github.com/autonull/hncm/blob/main/hncm.s5.md)

Important source-derived architectural guidance encoded here:

- CoLib's event algebra and closed-loop parse/train/induce/re-parse formulation.
- Its explicit finding that free generation and zero-shot pack swapping have failed in recorded tests even where teacher-forced copying/coding worked.
- The S5 hash-propose / content-price / speak-residual mechanism.
- The S3 content-addressed policy and behavioral certificates, corrected for prior failures of content embeddings alone.
- The S2 insistence on product-quality evaluation discipline and claims tied to gates.
- The S1 insistence that HNCM must remain a genuine byte-native language model, with a real neural competence path and honest scale accounting.
- The synthesis decision to reject S4 as a standalone architecture while preserving only individually revalidated mechanisms.

---

## Final instruction to the implementer

**Build `hncm-lab` as the control system that owns the experiment loop.** Do not begin by rewriting the model. First ingest the repository, reproduce its evidence, and create the experiment harness. Then have the system run the decisive registered tests, compose and evaluate bounded architecture combinations, and maintain a continuously updated best-tested model.

The user's job is to state the goal once and set a resource ceiling. The program's job is to do the research work, explain the evidence, and tell the user the next concrete action.

