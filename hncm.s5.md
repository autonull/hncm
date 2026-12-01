GitHub's blob pages hiccuped — let me pull the raw files instead.
Read the mechanism docs (`colib/README.md`, `copy-lm`, `pointer-adapt`) first, because the repo already contains the decisive clue for what to build — and what to delete. Here is the design.

# The Ledger LM

**One sentence:** a language model whose knowledge lives in a content-addressed, version-controlled, bit-priced ledger, and whose weights are only the *residual* — it scales knowledge without gradients, unlearns with proof, merges domains without interference, audits every byte, prices its own ignorance, and **cannot misquote what it knows**.

## 1. The reframe (forced by your own measurements)

Your record kills three doors and opens one:

- **E0 is dead**: quality parity fails at 20M because 7.24 MB of data gets memorized (train 0.917 vs held-out 1.589). Data, not architecture, is the wall.
- **The learned pointer is dominated**: your own ceiling table shows a *plain hash over an 8-byte key* beats the trained top-8 pointer (78.4% coverage @ 3.59x bytes/step with a 2 MB pack, vs 38.6% @ 1.56x). "Any exact copy of ≥8 B shares an 8-byte key" — the proposer is *complete*, not learned.
- **Zero-shot install failed** (3.513 vs 1.997 charged bpb) — but v0 addressed pack entries by **arbitrary id**. A new pack means cold parameter rows. Your §5 design already names the fix it never built: `e_c = Enc(bytes_c)`, "a new concept is a new point, not a cold parameter row."

The open door: **stop fighting the data wall with parameters. Convert data into exact memory, and shrink the learning problem to what memory cannot say.** Memorization becomes a feature — exact, auditable, deletable — instead of a pathology.

## 2. Architecture

Three emission channels, all exact-verified, all priced in real coded bits:

```
context h_t ──► Q₁ QUOTE-LIBRARY: hash(last 8 B) → pack bucket → longest exact span
            ├─► Q₂ QUOTE-CONTEXT: in-window hash → longest prior match + run length
            └─► N  SPEAK:         5M byte cortex, softmax over 256
                        │
                 emit argmin(bits) ──► byte-exact output + tag {copy@src | ~neural} + cost
```

- **The ledger** replaces the id-pack: entries keyed by content hash, exact bytes + usage prior + provenance + charge. Versioned as delta chains (your `memory` product, 40x). Ops: commit / diff / merge / revert / rm.
- **Arbitration is a price comparison, not a learned gate.** Your R10 lesson generalized: "the gate is a cost control, not a correctness predictor." Hash lookups are O(1); the only learned pieces are the usage/rank prior and the byte head. Verification before emission (your R10 verified decode) makes every quoted byte exact by construction.
- **Training is your hard-EM loop, unchanged**: DP over channel costs → hindsight-optimal parse → NLL on priors + byte head → re-parse. The cortex spends capacity *only* on the novel ~21.6% and on pricing — never on memorizing spans.
- **Sleep (the librarian, promoted from E2-future to the core loop)**: spans that repeatedly pay SPEAK bits are promoted into the ledger iff `ΔDL = bits_saved − 8·storage − index > 0` on a frozen holdout (`pack-doctor` already ranks net bits). **Continual learning with zero gradients and a monotone-bits certificate.** Novelty telemetry (your 4.11 vs 1.59–1.81) tells the model *what* to learn next: surprise-driven consolidation.
- **Sound generation**: parser-state masks over channels + typed-hole templates (P7, +0.077 coverage on record). Every returned program re-parses (you shipped 20/20). Temperature applies only to SPEAK; quotes are exact.

**Objective** (your accounting rules, verbatim): minimize charged description length — payload bits + ledger + index + model, amortized; recorded bits are the claim; charge the message, not the decision.

## 3. What I delete from your design

| delete | why (your measurement) |
|---|---|
| learned pointer head | dominated by hash proposer, 78.4% vs 38.6% |
| id-addressed pack | cold rows → zero-shot failure; content keys install for free |
| gate-as-correctness-predictor | R10: verification gives 100% precision; gate only budgets checks |
| E0 parity as the goal | falsified; the product is certificates + memory scaling |
| arity-n gated on "semantic generation" | re-claim as *structural soundness + provenance*, demonstrable now |

## 4. Why it is exotic, powerful, and scalable

Every capability is a **certificate**, not a benchmark vibe — and each maps to code you already ship:

| capability | certificate | substrate |
|---|---|---|
| Knowledge install without gradients | charged bpb drops, 0 steps, byte-exact | content keys + `pointer-codec verify` |
| Surgical unlearning | retired *content* never addresses; other files ±0.001 bpb; revert restores exactly | `pointer-pack rm` + delta chains |
| Zero-interference domain merge | merged per-domain bits ≤ specialist + ε, no gradients, no id collisions by construction | pack ops + hash keys |
| Per-byte provenance / hallucination surface | 100% tags, 0 SHA mismatches; quoted-vs-spoken ratio per artifact | `pointer-provenance` |
| Calibrated ignorance | per-span bits, OOD AUROC; a cost, not a fake probability | `pointer-novelty` |
| Cannot misquote what it knows | price-argmin forces the exact quote whenever one exists; API-name exactness = 100% when in ledger | verified decode |
| Sound code generation | 100% re-parse; semantic pass-rate reported honestly | `pointer-complete` + holes |
| Unbounded exact recall at flat GPU cost | needle recall byte-exact at 1 MB+, O(1) hash retrieval | `repo-memory` index |

**Scaling law to establish: charged held-out bits vs ledger bytes at fixed 5M parameters.** Knowledge capacity decouples from parameter count. The 7 MB data wall becomes a 7 GB ledger asset; retrieval is a hash, so inference compute stays flat while coverage climbs (your curve: 47% in-window → 78.4% at 2 MB). Relatives exist (kNN-LM, RETRO, Memorizing Transformers) — but they retrieve to *condition* a big LM. Here retrieval **is** the emission: exact, verified, priced, editable. That inversion is the architecture.

## 5. The one falsifiable research bet

**Content-addressing flips your P2 zero-shot negative.** Pre-registered: build the repo pack with content keys, install into the frozen code cortex with **zero** gradient steps.

- Gate: charged repo bpb ≤ **2.407** (your head-only fit) at 0 s fit; stretch ≤ **1.887** (your 1k-step fit).
- Baselines already on record: id-zero-shot 3.513 (fail), head-fit 2.407, replay-fit 1.887, LoRA r8 2.264 @ ~90 s.

Pass → zero-shot knowledge install is real and the fit was an addressing artifact. Fail → clean negative, everything else still ships. Either way: publishable.

## 6. Conclusive demo suite — one 3080, ~1–2 GPU-days, two seeds

| # | demo | gate | baseline | cost |
|---|---|---|---|---|
| D0 | memory-scaling curve: pack 6 KB→60 KB→600 KB→2 MB, frozen model | monotone charged-bpb drop; coverage ≥75% @ 2 MB | no-pack; gzip/xz as size instruments only | minutes, CPU |
| D1 | **zero-shot install** (§5) | ≤2.407 charged, 0 steps | 3.513 / 2.407 / 1.887 / LoRA 2.264 | ≤1 GPU-h |
| D2 | unlearn + revert | 0 retired-content hits; deleted file ±ε of no-pack; others ±0.001; byte-exact restore | shipped `pointer-pack` | minutes |
| D3 | provenance + grounding meter on ≥756 KB | 100% tags, 0 mismatches | shipped | minutes |
| D4 | novelty AUROC, 2 OOD sets, 2 seeds | ≥0.95 | byte-LM NLL confidence | minutes |
| D5 | sound completion, 100 held-out prompts | 100% re-parse; report unit-test pass rate | byte-LM compile rate (**measure it — you never did**) | ≤1 GPU-h |
| D6 | merge two repo packs, then delete one | per-domain ≤ specialist + 0.01; survivor unchanged | weight merging can't certify this | minutes |
| D7 | **data-wall reversal**: rerun your 20M E0 code arm with ledger channel on/off | the +0.123 regression halves; train/val gap narrows | your `RESULTS-CODE-20M.md` | ≤½ GPU-day |

D7 is the deep one: if overfitting was memorization, delegating it to the ledger reopens the parameter axis. New code needed is small: content-key encoder + usage prior, price-argmin arbitration, consolidation loop, merge op. Everything else is `cml/codec.py`, `cml/pointer.py`, `cml/copylm.py`, pack ops, and the repo index.

## 7. Claims we will not make (your §10, extended)

No text-compression win (your 100 MB negative stands). No quality parity with frontier LMs. No free-running semantic brilliance from a 5M cortex. Coverage is for the *structured world* — code, APIs, logs, schemas, records — where ≥8 B exact repeats dominate; novel prose stays SPEAK-heavy and we say so. All numbers charged, two seeds, frozen holds.

**The pitch in one line:** everyone else scales weights and hopes knowledge follows; the Ledger LM scales a provable memory and keeps the weights for what's left — and every claim it makes comes with a receipt. Start with D2/D3/D6 (minutes, shipped code), then D1 — that single number decides whether this is a product line or a paper.
