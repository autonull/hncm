# AC-1: The Arithmetic Cortex as a Real Language Model

The previous spec was a wrapper because it made a virtue of a weakness: a 5.2M-parameter trunk trained on 10 MB cannot be a language model, and renting a frontier model for every neural span is a crutch, not an architecture. The repo's "P0 falsified" was not an architecture falsification — it was a **data-starvation result** (20M params on ~2.5M tokens memorizes the split; that is arithmetic, not destiny). The fix is not a better excuse. The fix is to build the trunk as a real LM at real scale, and make the ledger machinery *additive superpowers of a competent model* rather than substitutes for competence.

Here is the complete, self-contained specification. No hybrid socket. No semantic ceiling as a design feature. No zero-neural crutch.

---

## 1. What changes, decisively

| Old (v1.0) | New (AC-1) | Why |
|---|---|---|
| 5.2M cortex, 10 MB data | 1B–7B trunk, 300B–15T tokens | Competence is bought with scale; there is no shortcut |
| Hybrid socket rents frontier semantics | The trunk *is* the semantics | A real LM generates; tools are optional, not load-bearing |
| Copy replaces generation | Copy is one *action* a competent model chooses | Pointer-generator done right, at scale, with verification |
| "Semantic ceiling" | Parity with same-compute dense baseline is a **gate** | The architecture must earn its keep |
| Byte-at-a-time trunk | Byte-latent event trunk (patched spans) | Compute-efficient, still byte-exact at the ledger |
| Deletion claimed broadly | Deletion provable for pack-resident content; weights never see it | Pack-agnostic competence is the mechanism |

The core insight survives and gets stronger: **train a real retrieval-native LM whose action space includes verified exact copy, whose objective is coded length, and whose knowledge ledger is charged, editable, and provably retirable.** The model learns to *reason fluently over exact content* and to *emit exact content by pointer when that is cheaper*. Grounding is incentivized by the loss, not by RLHF. Provenance is by construction. Deletion is provable for installed knowledge. Confidence is bits. These are now properties of a *real* LM.

## 2. Scale tiers (the regime that produces a real LM)

Training FLOPs ≈ 6·N·D. Effective H100 throughput ≈ 4×10¹⁴ FLOP/s.

| Tier | Params N | Tokens D | Data size | FLOPs | Wall-clock | What it proves |
|---|---|---|---|---|---|---|
| A — real LM | 1B | 300B | ~1.2 TB | 1.8×10²¹ | ~1 day / 64 H100s | Fluency, reasoning, code; parity gate |
| B — strong | 7B | 15T | ~60 TB | 6.3×10²³ | ~18 days / 1024 H100s | Frontier-adjacent small model |
| C — frontier | 30B+ | 15T+ | — | 10²⁵+ | lab-scale | Not required to prove "real LM" |

The repo's regime was ~8×10¹³ FLOPs on ~2.5M tokens. Tier A is **~10⁵× more data and ~10⁷× more compute**. That is the change that matters. Everything else is engineering.

## 3. Architecture

```
OBJECTS
  C   trunk weights (h_C): byte-latent event transformer, 1B–7B
  P   pack: exact byte-span library (h_P), charged, versioned, retirable
  H   chain: exact episodic history (h_H), ~40x amortized
  I   index over P ∪ H: suffix/path index + learned pointer proposals
  W   working window: bounded attention state (KV-cache lives here)

TRUNK
  Bytes → patches/events (e.g., 8–32 byte latent patches) → transformer
  → event-level hidden state. No BPE boundary pathology; sequence length
  reduced by patch factor; ledger remains byte-exact.

ACTION SPACE (per event step, masked by parse-state σ_t and policy)
  NEURAL(span)          emit from trunk distribution p_C(·|s_t); tagged ~neural
  COPY(src,off,len)     deref exact bytes from P/H/W; SHA-verified; tagged copy@offset
  ABSTAIN(reason)       priced halt
  [TEMPLATE(id,fills)]  gated extension; typed holes; not load-bearing

ROUTING
  Archivist head proposes copy pointers (self-supervised exact-match targets)
  Synthesizer head proposes neural spans (the real LM)
  Gate head masks invalid actions (soundness) and enforces policy
  Selector: greedy | beam B | bit-budget β | verifier-guided search
  Arithmetic coder prices the chosen action; CDF derived from packed model

EMISSION  e_t = (bytes, tag, src, cost_bits, checks) → appended to H via exact delta
COST      c(a) = −log₂ p_C(a|s_t);  recorded = Σc + charge(P) amortized
INVARIANT recorded size = code entropy + charge, reconciled by round-trip
REPLAY    (h_C, h_P, h_H, input_hash, B/β, seed) → identical bytes and cost
```

The trunk is a real LM. The coder is the accountant. The copy head is an *additional grounded action*, not a replacement for intelligence. Reasoning is neural computation over the working window and retrieved exact content, optionally searched and verified. The bit-cost prices and audits; it does not reason.

## 4. Memory and the knowledge/competence split

- **Competence in weights:** language, reasoning, code structure, retrieval skill. Learned at pretrain scale.
- **Content in the pack:** facts, documents, codebases, user data. Installed as exact spans; *never gradient-updated into weights*.
- **Pack-agnostic competence:** pretrain with *many different packs* (per-document, per-domain, rotating) so the model learns to use *any* ledger fluently. At install time you build the pack and index — no content fit required. This is what makes deletion provable: the weights never saw the content.
- **Optional domain fit:** style/format adaptation on non-sensitive data only; never on deletable content. The 34s fit becomes a convenience, not a necessity.
- **Episodic memory:** exact version chain; retrieval is propose → verify → dereference. Unbounded addressable memory; bounded working compute. No infinite-attention claim.

**Deletion semantics (precise):** `pack rm` → retired ids never parse; recall scan re-encodes H. Provable for pack-resident content. World knowledge baked into pretraining weights follows standard approximate unlearning and is *not* claimed provable. This is honest and covers the valuable case: your code, your documents, your users' data.

## 5. Training recipe (concrete)

1. **Data:** Tier A/B corpus, deduplicated, quality-filtered, code+text+math. Deletable content excluded from pretraining; it lives only in packs.
2. **Objective:** coded-length over the typed action space. Loss = −log₂ p(oracle action sequence) = arithmetic code length. This *is* MDL-native training; no separate reward model.
3. **Copy targets:** self-supervised longest-exact-match between stream and pack/context via suffix index. Where a copy is cheaper, it gets probability mass; the model learns to prefer grounded emission because it costs fewer bits.
4. **Retrieval competence:** rotating packs during pretrain; the model must answer using *this* pack, not memorized content. Ablation: pack removed → performance on content tasks collapses (proves it is using the ledger, not weights).
5. **Soundness:** parse-state masking trained on code/structured output; invalid actions are inexpressible at inference.
6. **Epistemics:** ABSTAIN trained on unanswerable/no-grounded-path examples; OOD price threshold at inference. Verifiers (parsers, tests, checkers) for semantic correctness in search mode.
7. **Curriculum:** neural-only warmup → introduce copy actions → joint coded-length training → soundness/abstain fine-tune. No RLHF required for grounding; preference tuning optional for style.

## 6. Operating modes

| Mode | Behavior | Use |
|---|---|---|
| STANDARD | competent neural generation + copy when cheaper | general LM use |
| GROUNDED | factual claims require copy coverage or verifier pass | factual QA, citation |
| AUDIT | zero-neural; copy-only; abstain otherwise | extractive compliance |
| SEARCH | budgeted beam + verifiers; every hypothesis priced and provenanced | reasoning, code synthesis |

No mode rents external intelligence. Tools/verifiers are optional accelerators, not the source of competence.

## 7. Capability claims (now properties of a real LM)

| Capability | Mechanism | Status |
|---|---|---|
| Real fluency/reasoning/code | scaled trunk, real data | **gate Q1/Q2 below** |
| Corruption-free recall | copy = verified dereference | proven by substrate (0 mismatches) |
| Attribution by construction | every byte tagged copy@offset or ~neural | proven |
| Provable deletion + recall | pack-only content; rm; re-encode chain | proven for pack content |
| Priced epistemics (OOD) | payload cost vs installed pack | proven separation; two seeds required |
| Sound structured generation | parse-state masking | proven (20/20 re-parse) |
| Unbounded exact memory | chain + index + pointers | proven (40x / 20.7x) |
| Reproducible cognition | hash-tuple replay | proven |
| Grounding incentivized by loss | coded-length objective | architectural; validate at scale |

## 8. The proof plan — it must pass *both* bars

**Real-LM quality gates (vs same-compute dense transformer baseline, no ledger):**

| Gate | Metric | Acceptance |
|---|---|---|
| Q1 | held-out bpb/perplexity, text+code | AC ≤ baseline + noise; copy should *help* on repetitive/structured content |
| Q2 | MMLU, ARC, HellaSwag; HumanEval, MBPP | parity or better at matched compute |
| Q3 | GSM8K/MATH with verifiers, matched FLOPs | parity or better; report bits + provenance |
| Q4 | needle-in-haystack, 100k–1M via pack/chain | AC dominates (exact pointers) |

**AC capability gates:**

| Gate | Metric | Acceptance |
|---|---|---|
| G0 | bitstream round-trip + reconciliation | exact, SHA |
| G1 | corruption on 10,000 seeded facts | 0 on copied spans; selection accuracy reported |
| G2 | deletion: post-rm parses + recall | 0; 100% seeded recall |
| G3 | OOD calibration, named suite, two seeds | AUC ≥ 0.90; OOD ≠ answerability, stated |
| G4 | soundness re-parse rate | 100% or refusal |
| G5 | replay exactness | identical bytes + cost |
| G6 | pack-ablation | content-task collapse when pack removed (proves ledger use) |

**Kill criterion:** if Q1/Q2 fail at matched compute, the typed action space is hurting — fix the training or the architecture; do not ship a worse LM and call it accountable. If Q1/Q2 pass and G0–G6 pass, AC-1 is a real LM with capabilities no weights-only model can offer. That is the conclusive result.

## 9. Claims we will not make

Beating frontier models without frontier compute. Truth detection via bit-cost alone. Free search. Infinite attention. Provable deletion of pretraining knowledge. Speed records. Any public number before two seeds and the matched-compute baseline.

## 10. Why this is conclusive

There is no architectural barrier to real competence here — the barrier was the regime, and the regime is now specified. AC-1 is a retrieval-native, byte-latent, typed-action LM trained at real scale with a coded-length objective, an exact charged ledger, verified copy-as-emission, provable pack deletion, priced epistemics, sound decoding, and deterministic replay. Every component is trainable with standard machinery; every capability is either already measured in the substrate or gated above. The model reasons because it is a real LM. It is accountable because the ledger is the mechanism. Those are no longer in tension.

**Build order:** (M0) byte-latent trunk + coded-length objective at 300M/50B tokens, prove Q1 parity; (M1) add copy actions + rotating packs, prove G6 and Q4; (M2) scale to Tier A, prove Q1–Q4 and G0–G5; (M3) soundness/abstain/search, prove Q3 and G3–G4; (M4) Tier B if warranted. Each milestone has a kill rule. No milestone depends on renting intelligence.

This is the real thing. Feed it the compute in §2 and it passes the gates in §8, or the gates tell you exactly what to fix. No excuses left.

----

# The PoC is a different experiment from the target

The target (§2 of AC-1) is where you spend compute to **buy quality**. The PoC is where you spend compute to **remove architectural risk**. Those are not the same experiment, and conflating them is what makes the plan look unaffordable. The novel claims — typed actions, coded-length training, ledger-use, verified copy, provable deletion, priced epistemics, replay — are **scale-invariant mechanisms**. They can be proven at 10M–60M parameters on a single 3080 in hours. The only claim that needs scale is "useful absolute quality," and that claim is not architecturally risky; it is the established scaling-law bargain. You do not pay frontier compute to find out whether the mechanism works. You pay it later, once the mechanism is proven, to make the model good.

So the PoC proves three things cheaply:
1. **The trunk is a real trainable LM** whose quality matches a same-compute dense baseline (relative parity — the architecture doesn't hurt).
2. **Every AC mechanism holds end-to-end** at small scale (the capability gates).
3. **The parity trend extrapolates** via a micro scaling sweep, so you have evidence the architecture stays additive as you scale — without paying for scale.

## The correction that makes small scale work: data-optimal, not param-heavy

The repo's trap was 20M params on ~2.5M tokens — wildly overparameterized, so it memorized. The fix at PoC scale is not more params; it is the **right data/param ratio**. Use ~20–100 tokens per parameter. A 10M model on 200M–1B tokens is a real (small) LM that learns language instead of memorizing a split. That is ~100–500× more data than the repo used, still trivial in absolute terms, and it fits on the GPU you already have.

| PoC tier | Params | Tokens | Data size | FLOPs (6ND) | Time on one 3080 |
|---|---|---|---|---|---|
| Smoke | 10M | 200M | ~0.8 GB | 1.2×10¹⁶ | ~10 min |
| Parity | 30M | 600M | ~2.4 GB | 1.1×10¹⁷ | ~1 hr |
| Strong-small | 60M | 1.2B | ~5 GB | 4.3×10¹⁷ | ~4 hr |
| Overtrained-small | 10M | 1B | ~4 GB | 6×10¹⁶ | ~35 min |

Total PoC budget: **under a day on one 3080, ~5 GB of data, zero frontier spend.** The repo already trains 5.2M runs; this is a modest, data-rich step up on the same hardware.

## What you assemble vs. what you train

Almost everything exists in the substrate. The PoC trains only the **new integration**:

- **Reuse as-is:** `pointer-codec` bitstream + reconciliation (G0), `pointer-provenance` tagging, `pointer-pack rm` + recall, `memory`/`repo-memory` chain + index, `pointer-novelty` pricing, `patch-guard` exactness, `pointer-complete` parse-masking.
- **Reuse as initialization:** the 5.2M run as the neural head; `copy-lm`'s self-supervised copy head.
- **Train new:** the typed-action trunk (NEURAL + COPY + ABSTAIN) with the coded-length objective, and **pack-agnostic retrieval competence** via rotating packs during pretraining. This is the only genuinely new training, and it is small.

## PoC milestones and the gates they prove

| Milestone | Run | Gates proven | Cost |
|---|---|---|---|
| **P0 — substrate** | assemble existing parts | G0 round-trip/reconciliation, G5 replay, G2 deletion+recall, G4 soundness | minutes; mostly exists |
| **P1 — parity** | 30M/600M AC vs same-compute dense byte/patch baseline | Q1-small: held-out bpb AC ≤ baseline + noise | ~2 hr (both arms) |
| **P2 — ledger-use** | add COPY + rotating packs; pack-ablation test | G6: content-task collapse when pack removed; G1: 0 corruption on 10k seeded facts | ~1 hr |
| **P3 — epistemics** | small named OOD suite, two seeds | G3: AUC ≥ 0.90; OOD≠answerability stated | ~30 min |
| **P4 — scaling trend** | AC vs dense at 5M/10M/20M, each data-optimal | loss-vs-FLOPs curve: AC ≤ dense across sweep | <1 hr total |

**P2 is the decisive one.** If the model answers content questions using the pack, and those answers collapse when the pack is removed, you have proven it is *using the ledger, not memorizing weights* — which is the exact mechanism that makes deletion provable and recall corruption-free. That proof does not require a big model. It requires a controlled ablation, which is cheap.

**P4 is the trick that substitutes for scale.** Three small matched-compute runs give you a loss-vs-compute curve for AC and for dense. If AC sits at or below dense across the sweep, you have empirical evidence the typed action space is not a tax and the trend extrapolates. You have not *proven* Tier-A parity, but you have removed the architectural doubt for under an hour of GPU time. The remaining quality gap is a compute spend, not a design question.

## What the PoC does not prove (honest scope)

It does not prove useful MMLU/HumanEval scores, 1M-token needle retrieval, or frontier reasoning. Those need Tier A. It proves the **invention is sound and additive**: the mechanisms hold, the model uses the ledger, the architecture doesn't hurt at matched compute, and the scaling trend is favorable. That is precisely the set of claims that is *risky* and therefore worth testing first. "Scale buys quality" is not risky and does not need a PoC.

## This week, on the existing 3080

```
# P0: prove the substrate still reconciles and replays
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000 --in tests/test_mcp.py
uv run cml pointer-pack rm --run ... --id <seeded>   # then recall scan over chain

# P1: data-optimal parity (extend corpora.py beyond enwik8 to a 600M-token mix)
uv run cml train --model ac-trunk --params 30M --tokens 600M --objective coded-length
uv run cml train --model dense-baseline --params 30M --tokens 600M   # matched compute
uv run cml eval --bpb --heldout both                  # Q1-small

# P2: rotating packs + ablation
uv run cml train --model ac-trunk --packs rotating --params 30M --tokens 600M
uv run cml eval --content-tasks --pack present
uv run cml eval --content-tasks --pack removed        # G6: must collapse
uv run cml eval --seeded-facts 10000                  # G1: 0 corruption on copies

# P4: micro sweep
for N in 5M 10M 20M; do uv run cml train --model ac --params $N --tokens 20x$N; \
                        uv run cml train --model dense --params $N --tokens 20x$N; done
uv run cml plot --loss-vs-flops ac dense              # AC must sit ≤ dense
```

## The budget line

**One 3080, under a day, ~5 GB of data, zero rented intelligence.** That is the PoC. It falsifies or confirms every novel architectural claim. If it passes, you have a de-risked invention and a scaling curve, and the Tier-A spend becomes a justified engineering decision rather than a gamble. If it fails, the gates tell you exactly which mechanism broke, at a cost of hours instead of weeks. That is how you make it work conclusively without first buying a cluster.

