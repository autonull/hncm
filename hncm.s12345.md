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
