# Ledger-LM: a pointer-first language model where knowledge is a file, not weights

**Tagline: every byte has a receipt.** The network is a tiny router; the knowledge is an installed, versioned, editable pack; every output byte is either an attested copy or a priced guess — and the system can *prove* which.

## 1. The inversion (why this escapes your falsified P0)

Your ledger already contains the answer. P0 died because a 5–20M net asked to *be* the knowledge memorizes its 7–10 MB split (train 0.917 vs held-out 1.589). But your measurements also show: copy fraction 0.62–0.655, covered spans ~2.0 bpb, uncovered tail 4–5.6 bpb, 1.73 B/decision, 20/20 valid completions after a 102 s fit. **The net is already good at routing; it is only bad at knowing.**

So change the division of labor:

- **Knowledge scales as pack bytes** (data: exact, inspectable, diffable, deletable) — not parameters. Memorization stops being the failure mode and becomes the *product*, because every memorized byte is indexed, attributed, and deletable.
- **The net shrinks to a router + hole-filler** (~1–5M): pick the next span, or abstain. Routing over an installed library is a low-entropy task matched to your data budget.
- **The tail becomes counts, not neurons.** Your own N9 result: order-2 count tables beat the 25 kB GRU at budget. The default fallback needs *zero GPU*.

This is not a new research axis (your §7 forbids it) — it's a re-aim of P1–P8 from "codec" to **certified knowledge runtime**, and it makes P9's paper about *guarantees*, not bpb parity.

## 2. Architecture

One decoder, one ledger, four actions:

```
decision stream:  COPY(pack_id, offset, len)   → memcpy, exact, receipt: pack@offset
                  HOLE(typed_slot)             → filled only from type-checked pack spans
                  NEURAL(byte)                 → small trunk or order-2 count tail; tagged ~neural, priced
                  ABSTAIN                      → emitted when best continuation's bit price > threshold

ledger (per output): [action, source, bits]  → 100% coverage, SHA-256 round-trip, novelty price per span
```

**The key fusion — the one piece of genuinely new engineering:** your two codebases have never been joined. H-NCM's `concept_lm.py`/`codec.py` (dictionary + first-order counts + chunked DP, CPU, *trained by counting in seconds*) becomes the **pack compiler**; CoLib's pointer runtime becomes the **executor**. Knowledge install is then:

1. `cml pack compile <repo>` — CPU, seconds-to-minutes, no gradients. Kills your "not zero-shot" negative.
2. Optional `pointer-adapt` 34 s LoRA polish — an *upgrade*, never a requirement.

**Changes to make:** delete the byte-parity objective entirely; replace the neural tail with the count tail; add ABSTAIN and typed HOLE to the action space (P7's +0.077 coverage becomes a feature, not a gated product); add a symbol-table gate (AST-parse the pack, CPU); sweep trunk d128/d256 vs d448 (minutes each — smaller may *win* now that knowing is outsourced).

## 3. The unique capabilities — certificates, not statistics

Every component has prior art; **no system offers output-level structural guarantees from one small model**. That's the breakthrough class:

| Capability | Ledger-LM | Weight-based prior art |
|---|---|---|
| **Provenance** | Every byte tagged `copy@offset` or `~neural`; 0 mismatches on 436K tags (already measured) | kNN-LM/RETRO interpolate retrieval statistically; no per-byte exact ledger [[2]] |
| **Knowledge edit** | `pack edit` → all output changes attributable to the edit, **zero unattributed drift**, auditable byte-by-byte | ROME/MEMIT edits cause gradual and catastrophic forgetting [[16]] |
| **Unlearning** | `pack rm` → retired ids *cannot parse* (structural); plus canary probe. Worst case: exact unlearning by retraining the 5M router in minutes | "Certified" unlearning = statistical closeness to retraining; exact = retrain from scratch [[27]] — unaffordable at 70B, trivial at 5M |
| **API hallucination** | Symbols only from installed pack's symbol table → 0 nonexistent APIs *by construction*, each with a receipt; version-pinned | Constrained decoding reduces but doesn't certify or attribute API hallucinations [[30]] |
| **Install/adapt** | New domain: CPU count-install in seconds, KB-sized, versioned, diffable; optional 34 s fit | RAG re-retrieves per query into a finite context window [[40]]; fine-tuning needs gradients and risks drift |
| **Epistemics** | Per-span exact bit price → calibrated ABSTAIN; "I don't know" is a budget, not a vibe (2.27× OOD separation already measured) | Entropy-based confidence is pack-blind |

The strategic point: **frontier labs cannot match these at any scale**, because diffuse weights cannot give addressing-level deletion or edit-locality certificates. You win on guarantees, where compute is irrelevant — not on quality, where you're data-capped.

## 4. The conclusive demo suite (one 3080, ≤ 1 day, two seeds, pre-registered)

All gates are exact/structural, so none needs scale to be convincing. Follows your own fair-eval rules: unit first, named baseline, frozen holds, charged pack.

| # | Demo | Unit / gate | Baseline | Cost |
|---|---|---|---|---|
| D1 | **Zero-gradient install**: compile pack from a held-out repo, no training | exact held-out line rate ≥2× no-install (base: 17.6%); install ≤60 s CPU; SHA-exact | same trunk, empty pack; counts-only router | CPU, ~min |
| D2 | **Surgical edit**: rename one API in the pack; 50 fixed prompts | edit success 100%; **unattributed changed bytes = 0** (every changed byte tagged `copy@edited-span`) | 34 s LoRA fit — measure its drift | CPU, seconds |
| D3 | **Certified unlearning**: canary pack → elicit → `rm` → 100 canary prompts × 2 seeds | 0 canary bytes emitted; retired ids rejected structurally; standard verify/complete/novelty unchanged | none needed — the certificate *is* the result | CPU, seconds |
| D4 | **API gate**: 100 completions against installed library | nonexistent symbols = 0; re-parse 100%; report semantic pass honestly | unconstrained trunk's hallucination rate | GPU ≤30 min |
| D5 | **Priced abstention**: in-domain vs enwik8 + deleted-pack questions | AUROC of bit-price vs trunk-entropy confidence; threshold picked on dev, reported on frozen hold | entropy baseline | CPU, one encode pass |
| D6 | **Agent memory** (mostly shipped): MCP over the 80-file repo | 20 questions, 100% exact `path:line` citations, SHA on every read | — | CPU |

**The five-minute live demo a frontier lab cannot run:**

```
cml pack compile ./fake_lib            # install a fictional API, no gradients, ~seconds
cml pointer complete --prompt '...'    # correct use, every symbol receipted pack@offset
cml pack edit --span 'connect' ...     # change the signature
cml pointer complete ...               # outputs update; drift audit: 0 unattributed bytes
cml pack rm fake_lib                   # delete the knowledge
cml pointer complete ...               # ABSTAIN; canary probe: 0 emissions, retired ids never parse
cml pointer-novelty --in ood.txt       # price spikes 2.27x — the model knows it doesn't know
```

Install → use → edit → delete → abstain, live, on a 3080. GPT-class models cannot unlearn on stage.

## 5. Build plan (~48 h, mostly wiring)

- **Exists:** pointer runtime (verify/trace/complete/adapt/novelty/pack ops), count/DP machinery, repo-memory + MCP, retired-id rejection, 120 tests.
- **New, small:** `pack compile` adapter (H-NCM → CoLib pack format, ~200 lines), ABSTAIN action (threshold on existing novelty price), AST symbol gate (~150 lines), edit-drift auditor (diff ledger tags, ~100 lines), canary + D1–D5 harnesses.
- **GPU budget:** two seeds × (optional 34 s fits + D4) + trunk-size sweep < 2 h total. No new training data required — the demos test *structure*, which sidesteps your data wall entirely.

## 6. Kill rules and honest scope

- If counts-only routing matches the neural router (plausible — your first-order tables are strong), **drop the net from the copy path and ship CPU-only**; the net earns its place only on holes. That's a better product, not a failure.
- If D2 shows unattributed drift, the router is pack-sensitive in uncontrolled ways — freeze decision caches per prompt and investigate before claiming the certificate.
- If the symbol gate craters semantic pass rate, report it: sound ≠ useful.
- **Not claimed:** open-domain prose quality (free-running still diverges in ~2 events), any speed claim (11,000× slower than zstd stands), training-set unlearning without retraining (but retraining costs *minutes* at 5M — say so). Product surface: code, APIs, docs, agent memory — where exactness dominates and your substrate already wins.

**The one-sentence pitch:** *Don't scale the model — scale the library. Ledger-LM is the first language model whose knowledge you can install in seconds, audit per byte, edit without drift, and delete with a certificate — demonstrated conclusively on a single 3080, because the guarantees are structural, not statistical.*

