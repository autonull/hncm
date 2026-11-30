# The harvest: every product, measured, and what to do next

Status: 2026-11-30. One page over the whole line. Each row names its
surface, its measured evidence, its cost, and the honest claim. The
last section is the decision, not a wish list.

## The line in one sentence

**An exact, attributable concept memory over an installed pack: it
codes, adapts, completes, and prices novelty, and every byte is
accounted for.**

The quality claim (equal bpb to a byte transformer) is dead at 20M and
7-10 MB of data (`colib/RESULTS-NEGATIVE.md`). The memory line is real.

## The products

| # | product | surface | measured | cost | honest claim |
|---|---|---|---|---|---|
| P1 | exact codec | `pointer-codec encode/decode/verify` | 0.620 copy, 1.7334 B/decision, exact 756,752 B | 5.2M model, 5.9 KB pack | exact span emission, not compression (14.6% > xz, 11,000x slower) |
| P2 | pack adapter | `pointer-adapt` | repo 1.625 -> **1.287** payload bpb (−21%), source −0.006, exact | 34 s, 1k steps | a new domain is a fit, not a model run; zero-shot still fails |
| P3 | provenance | `pointer-codec trace`, MCP `pointer_provenance` | 436,560 tags, 0 mismatches | same encode pass | every byte `copy@offset` or `~neural` |
| P4 | completion | `pointer-codec complete`, `pointer-genfit`, `pointer-gate`, MCP `pointer_complete` | base 16/20 valid (3 statement); fit **20/20 statement**; hole 9/10; 0 tag mismatches | 10 s/program; 102 s fit; +0.43 codec bpb | sound, complete-by-construction; semantic correctness untested |
| P6 | repo memory + pack ops | `cml repo`, `pointer-pack ls/rm/diff` | exact history; retired ids never parse | prefix replay | exact memory; pack edits are data edits |
| P8 | novelty telemetry | `pointer-novelty` | 1.59-1.81 in-domain vs **4.11** OOD (2.27x), exact | one encode pass | relative cost, not a probability |
| P9 | paper + benchmark | planned | negatives + gates recorded | writing | a strong negative with reusable products |

Not harvested, on purpose: P5 (slower than zstd), P7 (gated by E1),
compression and frontier-LM claims (falsified).

## The end-to-end user story (all shipped)

```bash
cml pointer-codec verify --run concept-pointer-code-a512-s8000 --in f.py
cml pointer-codec trace  --run ... --in f.py --limit 5
cml pointer-novelty      --run ... --in f.py --baseline in_domain.py
cml pointer-adapt        --base ... --steps 1000 --out my_repo
cml pointer-codec complete --run my_repo --prompt 'def solve(n):'
cml pointer-pack diff    --a ... --b my_repo
```

Install, audit, adapt, complete, edit. Every step is exact and priced.

The adapted run passes all three duties on one file: verify 0.524 copy
with **0 mismatches**, complete 33 valid bytes, novelty exact at 1.623
payload bpb. Adaptation does not break the other surfaces.

## What the whole says

1. **The architecture works as an exact memory.** Four independent
   duties (code, attribute, adapt, complete) share one cortex, one
   pack, and one forward pass. That is the north star's memory half,
   shipped and measured.
2. **It is not a language model in the quality sense.** Free-running
   diverges in ~2 events; the generated statements are structurally
   valid and semantically empty; parity is falsified at 20M.
3. **The binding constraint is data, not architecture.** 7.24 MB of
   code and 10 MB of text. A 5M model overfits it (train 0.917 vs
   held-out 1.589 at 20M). More parameters make it worse.
4. **The products are cheap to run.** 5.2M parameters, 20 MB on disk,
   5.9 KB pack, 34-102 s fits, sub-second encodes per 50 KB.
5. **One seed everywhere.** Every headline needs a second seed before a
   public claim.

## Decision

**Pursue P9 (paper + benchmark) and package the line; do not start a
new research axis.**

| option | why now | why not | verdict |
|---|---|---|---|
| **P9: paper + benchmark** | the negative is clean, the products are real, the gates and seeds are recorded | needs a second seed and a baseline table | **do it** |
| **package (`colib` CLI + docs)** | five surfaces exist; one entry point and a README make them usable | cosmetic if the claims stay internal | **do it, after P9's numbers freeze** |
| semantic generation | the only path to a real LM claim | needs more data or a generation-trained model at scale; both are new training jobs, not decoder fixes | **only with new data** |
| scale sweep (30M+) | tests the parity claim again | 7-10 MB caps it; 20M already overfits; a sweep would burn days to confirm the negative | **no** |
| P7 holes / E1 | +0.077 coverage over flat copy is on record | gated off; no product without semantic generation | **no** |
| compression / speed | a codec is a familiar product | 14.6% larger than xz and 11,000x slower; the claim is dead | **no** |

The one open research question worth a budget is **data**, not
parameters: a 10x larger code corpus with the same 5.2M model would
test whether the 5M code win (`−0.121 bpb`) survives when the model can
no longer memorize the split. That is one experiment, pre-registered,
with the same gates. Until then, the line ships as an exact memory.
