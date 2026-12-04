# Identity cards: the pack LM primitives

The Computronium discipline: every primitive carries an identity card —
the equation, deviations from the literature, validated limits, and the
verification level. These are the pack LM's cards.

## pack_embedding

- **Equation:** `W_span[i] = mean_{b in unit_i} W_byte[b]`; the byte
  rows are copied.
- **Deviations:** the pointer's embeddings are learned; the pack's span
  rows are *computed* (the ClosedFormRidgePlasticity idea).
- **Limits:** units are byte strings; the base is byte-only; the plain
  flat trunk.
- **Verification:** `test_pack_embedding_seeds_span_rows_from_bytes`
  (unit, exact tensors).

## freeze_trunk

- **Equation:** `dL/dθ = 0`; only `ψ = tok.weight` trains.
- **Deviations:** Computronium's `FrozenThetaAudit` clones tensors and
  checks `_version`/`data_ptr`; this checks `requires_grad` only. A
  version audit is the next level.
- **Limits:** one tensor, one GPU.
- **Verification:** `test_freeze_trunk_leaves_only_the_embedding_writable`.

## nested

- **Equation:** `logits_eval = logits[..., keep]`, with
  `keep = [0..n_eval) ∪ [n_model..n_model+256)` and the targets
  remapped from the eval pack to the model's byte rows.
- **Deviations:** the eval pack must be a prefix of the model pack.
- **Limits:** the byte rows are offset by the model's span count.
- **Verification:** `test_nested_rows_remap_the_eval_pack`.

## bits / charged bpb

- **Equation:** `bpb = Σ CE / (len(test_data) ln 2)`;
  `charged = bpb + pack_bytes * 8 / train_bytes`.
- **Deviations:** payload vs charged; the pack is charged once over the
  train split.
- **Limits:** exact test, fixed held-out slice; 2 seeds for a headline.
- **Verification:** the report's test digest and round-trip.

## train

- **Equation:** AdamW, `β=(0.9, 0.95)`, `wd=0.1`, warmup + cosine.
- **Deviations:** no local credit; PEPITA/LEMMA are rejected because
  backprop is not the bottleneck on one GPU.
- **Limits:** 6000 steps, batch 32, seq 512, d384 l8.
- **Verification:** seed and config are logged in `config.json`.

## induce

- **Equation:** `score(s) = count(s)(|s|-1) - (|s|+6)`; take the top
  `units` by score.
- **Deviations:** packs are nested prefixes; a candidate cache and a
  per-length resume cache.
- **Limits:** cap 16, `min_count` 16; a 15-length scan.
- **Verification:** `test_candidate_cache_is_a_prefix`,
  `test_length_candidates_cache_resumes`.

## The resource vector

`C = (compute, memory, energy, latency, plastic-state capacity)`:

| axis | pack LM |
|---|---|
| compute | ~14 min for A, ~27 min for B on one 3080 |
| memory | ~4–8 GB GPU; 89.7 KB pack at 4,096 spans |
| energy | not measured |
| latency | ~400 s per 98M-token arm |
| plastic state | ~786 KB ψ (512×384) + 4.8–90 KB pack |

## What is deliberately absent

PEPITA/LEMMA local credit, equilibrium dynamics, thermodynamic contrast,
substrate-coupled and rule-state plasticity, the six-axis trainer, and
the 96-spec registry do not bind a feedforward GPU LM. They are recorded
as rejected ideas, not omissions.
