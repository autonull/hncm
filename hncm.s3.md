# ExoLM — the exocortical language model

**Thesis: the weights are the processor, the pack is the memory, and the output is a program.** A frozen ~5M-param neural "glue" controller emits a typed instruction tape over an unbounded, exact, content-addressed span memory; a deterministic assembler expands it to bytes. Every capability your ledger couldn't ship (P0 parity, P5 speed, P7 holes, zero-shot install) is blocked by the *same* mistake — putting knowledge in weights. Your own evidence says so: 20M params memorize a 7MB split (train 0.917 vs hold 1.589), while a 5.9KB pack + 34s fit buys −21% bpb. So invert the scaling axis: **scale exact memory at fixed parameters.**

---

## 1. The three inversions (change whatever is necessary)

Each change directly overturns one recorded negative:

| Recorded negative | Root cause | Inversion |
|---|---|---|
| "Not zero-shot: a new pack needs a fit" | Policy embeds **learned span ids** → id-coupled to the old pack | **Content-addressed pack.** Spans are found by FM-index/suffix-array longest match; the controller sees *match features* (length, continuation counts, price, recency), never an id embedding. New pack = rebuild count tables (CPU, seconds). Install becomes gradient-free **by construction**. Your `copy-lm` content pointer already proves the head works without ids. |
| P0 falsified; free-running diverges in ~2 events; P7 gated on "semantic generation" | The neural part must *generate* knowledge it can't hold | **Programs, not tokens.** Output = `{COPY span@offset │ FIT template,holes │ EMIT byte}`. Long exact runs come from COPY; divergence is confined to short, priced EMIT residuals. Labels are **free**: your v7 DP exact-cover solver auto-labels any corpus with its cheapest program → pure imitation SFT, no RL, no new data. Holes (P7) ungate because templates are content-addressed too. |
| 20M overfits; more params make it worse; data wall at 7–10MB | Memorization forced into weights | **Knowledge never touches the trunk.** Trunk frozen, trained once on public data; domain knowledge enters only as pack data. Memorization is externalized, charged once, amortized flat-K — your v9 structural result becomes the *scaling law*, not a consolation prize. |

P0's dream — one distribution that codes and generates — survives: **decoding is arithmetic coding run in reverse.** The same prices that compress a file generate its continuation; temperature is a bit-budget knob; novelty telemetry falls out of the router for free.

## 2. Architecture

```
 query ──► working-pack assembler (CPU, ms)
           repo-memory search + delta chains (40x) + FM-index
                     │  exact spans + count-table prices (order-2 tail)
                     ▼
 byte ctx ──► frozen trunk (5.2M, reuse your a512 run)
              features: match-len, counts, price, recency, hole-type
                     ▼
              MDL router: argmin charged bits
           ┌─────────┼─────────┐
         COPY       FIT        EMIT
      (exact span) (template+  (neural byte,
                    typed holes) charged, grammar-masked)
           └─────────┼─────────┘
                     ▼
        deterministic assembler → bytes
        ledger: copy@offset / ~neural · SHA-256 · novelty price
```

- **Retrieval into the vocabulary, not the context.** Retrieved knowledge becomes *one decision per span* (O(1)), not cross-attention per token (O(n)). Attention stays ≤2KB; effective context = pack size. This is the exotic core: your `repo-memory` + `delta` chain become the LM's hippocampus, assembled per query.
- **Training recipe (fits your 3080):** (a) DP-oracle imitation for COPY/FIT decisions — your "DP==greedy on word dicts" finding means labels are near-deterministic, and on overlapping dicts DP beats greedy by +0.08–0.10, so the controller can *learn to beat greedy*, a measurable win; (b) byte CE on the EMIT path only; (c) hole-fill SFT from `template-pack` fills. All self-supervised from existing corpora. ≤2 GPU-hours per seed.

## 3. Capabilities no gradient-trained LM can offer

1. **Gradient-free knowledge install** — swap Python→SQL→CI-logs by swapping packs, seconds, CPU.
2. **Provable exact unlearning** — frozen trunk + deterministic decode ⇒ deleting a pack yields *byte-identical behavior*, verified by transcript SHA-256. "Retired ids never parse" upgrades from a data property to a **behavioral guarantee**. GDPR/copyright as an architecture, not a policy.
3. **Byte-granular provenance & license firewall** — every byte `copy@source` or `~neural`; private data never enters a gradient. Your P3, now load-bearing.
4. **Sound generation** — grammar-masked EMIT + typed holes ⇒ complete-by-construction, zero-shot (no 102s fit).
5. **Calibrated epistemics** — payload bpb as a per-span novelty price (your 2.27× separation), driving abstain/retrieve-more.
6. **Unbounded exact context** — "restore this function from 300 versions ago" via delta chains, SHA-exact.
7. **Compositional generalization at 5M** — unseen template×fill combinations via algebra, not scale.

## 4. The conclusive demo suite (one 3080, ≤1 GPU-day total)

Pre-registered, frozen holds (your pinned 756,752B slice `1ccd9ffc7f68`, 20 held-out headers seed 0, 1,823 versions, 80 files), two seeds, every gate byte-exact or hash-based — conclusive, not vibes.

| # | Demo | Gate (pre-registered) | Baseline | Cost |
|---|---|---|---|---|
| D1 | **Zero-shot install** | fresh pack, **0 gradient steps**, ≥0.3 bpb gain vs no-pack; ≥80% of your 34s-fit gain; install ≤5s CPU | pointer-adapt fit; no-pack trunk | CPU + existing run, ~1h |
| D2 | **Inverted scaling law** | pack 6KB→60MB: monotone ≥0.3 bpb per 10× at fixed 5.2M; parametric control 5M→20M reproduces your overfit | your P0 negative as the control arm | mostly CPU; ≤1 GPU-day |
| D3 | **Exact unlearning** | 100 prompts × 2 seeds: transcript SHA-256 **identical** pre-install vs post-delete; novelty price returns to OOD (≥2×) | none exists — that's the point | minutes |
| D4 | Provenance + soundness | 0 tag mismatches (E0); **100/100 re-parse, zero-shot** (extends your 20/20-after-fit) | your P4 fit gate | minutes |
| D5 | Compositionality | ≥2× exact-match on unseen template×fill pairs vs flat byte-LM, equal params/data | copy-lm / byte trunk | ≤1 GPU-h |
| D6 | Novelty calibration | AUROC ≥0.95, 2 seeds | same trunk's softmax entropy | minutes |
| D7 | History task | 100% SHA-exact restoration, attention ≤2KB | long-context impossible at 512 ctx | CPU minutes |
| D8 | Honest speed | ≥3× fewer forward passes/byte vs same-trunk byte-LM (your 1.73 B/decision → 8–30 with working packs) | equal-compute byte-LM, **never zstd** | minutes |

**48-hour order:** Day 1 = D1+D3 (the headline, mostly CPU against your installed run). Day 2 = D2+D5. D4/D6/D7/D8 fill the gaps. If D1 passes, "not zero-shot" is dead and the paper writes itself: *Scaling Laws for Knowledge at Fixed Parameters* — P9 with a positive core instead of only a clean negative.

## 5. Why this is novel (positioning)

Infini-gram shows suffix-array longest-match continuation scales to trillions of tokens with no training, but has no neural glue, no programs, no guarantees [[5]]. Memory3 externalizes knowledge as sparse KV blocks retrieved into attention — approximate, per-token cost, no exactness or unlearning [[11]]. Larimar does one-shot episodic edits via associative memory, but the memory is approximate and entangled with weights [[21]]. kNN-LM/RETRO interpolate retrieval into the distribution or context. **None emits an exact, priced, auditable instruction program over deletable memory with hash-verified behavioral guarantees.** The synthesis — MDL-native routing + content-addressing + assembler + ledger — is the invention, and every piece of it already exists in your repo.

## 6. Scalability & honest risks

**Scaling axes, all cheap:** pack bytes (FM-index handles TB-scale [[3]]), bytes-per-decision (coverage), pack composition (your merge/diff ops → federated, licensed knowledge packs). Parameters grow *only* when data grows — your one open question, unchanged.

**Pre-registered ways it can fail:** content-addressing may lose in-domain to your id-policy's 0.62 copy → ship a hybrid fast-path and report the delta; greedy longest-match is myopic → price-rank a DP candidate set (your overlap finding says this pays); the trunk's free-text ceiling stands — **no enwik8 claim, no zstd claim, no "beats GPT"**; if zero-shot install still fails, the 34s deterministic replay-fit remains the honest fallback tier.


