# Products — the collection, the ledger, and the evaluation

Status: 2026-12-04. One page for the whole collection: 18 product
sheets, the fair-evaluation rules and matrix, the P0–P10 ledger of gates
and claims, and the whole-line decision. `colib/README.md` is the goal
and the technique; `colib/RESULTS-*.md` are the evidence.

Every product sheet ends with an `Evaluate` block: unit, acceptance,
baseline, cost, fair read, and evidence.

## 0. Map

| section | question |
|---|---|
| §1 | how do I compare two products fairly? |
| §2 | what is in the collection? |
| §3 | what is each unit, baseline, and measured value? |
| §4 | which product should I study for a given duty? |
| §5 | what are the P0–P10 gates and claims? |
| §6 | what does the whole line say? |
| §7 | what do we do next? |
| §8 | how do I reproduce a comparison? |
| §9 | what is missing? |
| §10 | which claims are off-limits? |

## 1. Evaluate fairly

1. **Read the unit before the number.** The collection mixes payload
   bpb, a chain/raw ratio, byte-exactness, wall time, and valid-program
   counts. A ratio is not comparable to a bpb.
2. **Exactness is a gate, not a bonus.** "Exact" means a byte-for-byte
   round-trip with SHA-256. A size instrument is not exact.
3. **Name the baseline.** Raw bytes, one gzip, gzip over the
   concatenation, `xz -9e`, an empty pack, and the product's own base
   run are different baselines. Where no baseline exists, the sheet says
   "not measured".
4. **Fixed holds and seeds.** The codec/delta arm is the pinned
   756,752 B slice, sha `1ccd9ffc7f68`. Memory is 5 files / 1,823
   versions. Repo memory is 80 files / 1,320 versions. The pointer
   generation gate is 20 held-out headers, seed 0. Novelty is 50 KB,
   one seed. A second seed is named where it exists.
5. **Costs are per machine.** "CPU" means no model and no training.
   Pointer products need a 5.2M run (20 MB) plus a 5.9 KB pack; the
   run is local and gitignored. One 3080 is the reference GPU.
6. **A negative is a result.** `log-delta` loses to gzip on real logs;
   `pointer-codec` is larger than xz. Do not rank them as compression.
7. **Do not tune on the test.** The holds are frozen; a new number
   needs a new pre-registered run.

## 2. The collection

Each product is self-contained: its own README explains what it is,
how to run it, what it costs, and what it does not do. Products share
utilities under `cml/` but not documentation.

### 2.1 The CPU line (11)

| product | directory | one line |
|---|---|---|
| codec | [`codec/`](codec/README.md) | lossless byte codec for code, 6.3x exact, 9.4x frontier |
| delta | [`delta/`](delta/README.md) | exact version compression, 56.6x on hunk edits, CPU-only |
| memory | [`memory/`](memory/README.md) | exact history compression, 40x over 1,823 real versions |
| repo-memory | [`repo-memory/`](repo-memory/README.md) | exact searchable repo index, 20.7x on 80 files |
| memory-mcp | [`memory-mcp/`](memory-mcp/README.md) | MCP server: repo search, read, versions, diff |
| patch-guard | [`patch-guard/`](patch-guard/README.md) | apply a diff, refuse unless byte-exact |
| repo-delta | [`repo-delta/`](repo-delta/README.md) | exact delta between two commits, 85.8x on `README.md` |
| log-delta | [`log-delta/`](log-delta/README.md) | exact CI log history, 27.3x synthetic; loses to gzip on real logs |
| pack-doctor | [`pack-doctor/`](pack-doctor/README.md) | rank spans by net bits at the measured bpb |
| copy-lm | [`copy-lm/`](copy-lm/README.md) | byte LM with an exact copy head (research prototype) |
| template-pack | [`template-pack/`](template-pack/README.md) | exact templates, fills, provenance, search; audit, not compression |

### 2.2 The CoLib pointer line (6)

They need a local run (`runs/` is gitignored); the recipes are in
`TODO14.md` §5. The evidence paths are in `colib/`.

| product | directory | one line |
|---|---|---|
| pointer-codec | [`pointer-codec/`](pointer-codec/README.md) | exact span codec over an installed pack; audit, not compression |
| pointer-provenance | [`pointer-provenance/`](pointer-provenance/README.md) | every emitted byte `copy@offset` or `~neural` |
| pointer-complete | [`pointer-complete/`](pointer-complete/README.md) | sound completion; 20/20 statements after a 102 s fit |
| pointer-adapt | [`pointer-adapt/`](pointer-adapt/README.md) | 34 s domain fit, target −21% payload bpb |
| pointer-novelty | [`pointer-novelty/`](pointer-novelty/README.md) | exact payload cost, 4.11 vs 1.59–1.81 OOD |
| pointer-pack | [`pointer-pack/`](pointer-pack/README.md) | pack edits as data; retired ids never parse |

### 2.3 The byte-native LM line (1)

| product | directory | one line |
|---|---|---|
| struct-lm | [`struct-lm/`](struct-lm/README.md) | byte-native LM with a learned pack; charged −0.0949 text / −0.0531 code at 20M, 2 seeds; the C pilot shrinks the gap |

### 2.4 Not productized

| surface | why not |
|---|---|
| P0 equal-quality pointer LM | falsified at 20M (code +0.123, text +0.127 charged bpb); the byte-native pack LM is P10 |
| P5 fast decoder | 11,000x slower than zstd; no speed product |
| P7 arity-n holes | gated by E1; no product without semantic generation |
| P9 benchmark + paper | a publication, not a shipped surface |

## 3. The matrix (18)

| product | kind | unit | measured | baseline | exact | cost | status |
|---|---|---|---|---|---|---|---|
| `codec` | codec | payload bpb | 1.266 bpb, **6.3x** | raw; priced LZ 0.852 is a size instrument | yes (exact arm) | 19.5M model, installed once | shipped |
| `delta` | codec | payload bpb | 0.141 bpb, **56.6x** (2% in 20 hunks); 0.287, 27.8x | raw new | yes | CPU | shipped |
| `memory` | history | chain/raw | **40.0x** over 1,823 versions | gzip 6.1x (chain 6.5x better) | yes | CPU, ~2 min | shipped |
| `repo-memory` | history | index/raw | **20.7x** over 80 files / 1,320 versions | per-file gzip 2.9x; global gzip 25.6x | yes | CPU, 34 s | shipped |
| `memory-mcp` | interface | tools | 5 tools, SHA on every read | none (interface) | yes | CPU | shipped |
| `patch-guard` | guard | exit 0 iff exact | exact or refusal | fuzzy patch | yes | CPU | shipped |
| `repo-delta` | history | payload B | 22,830 -> **266 B (85.8x)** | full blob | yes | CPU | shipped |
| `log-delta` | history | chain/raw | 27.3x synthetic; **0.39 vs gzip** real | gzip over the concatenation | yes | CPU | shipped; loses as compression |
| `pack-doctor` | diagnostic | net bits | 498/1,024 spans kept | byte-saving rank | n/a | CPU | diagnostic |
| `copy-lm` | research | span precision / coverage | R10 38.6% coverage at 3.41 checks/B, 1.56x steps | unverified pointer (R9); no flat byte-LM parity | copies verified exact | GPU, d448 | prototype |
| `template-pack` | research | install-score literal bpb | +0.163 over empty; within 0.002 of own pack; net -0.038 | empty pack; B's own pack | fills exact | CPU | prototype |
| `pointer-codec` | codec | payload bpb / copy | 0.620 copy, 1.7334 B/decision | raw; xz -9e is 14.6% smaller | yes, 756,752 B | 5.2M + 5.9 KB pack | shipped |
| `pointer-provenance` | audit | tags / mismatches | 436,560 tags, 148,944 copies, **0** mismatches | none | yes | one encode pass | shipped |
| `pointer-complete` | generation | valid 32+ B programs | base **16/20** (3 with a statement); fit **20/20** | free sample 0/32; no byte-LM compile baseline measured | every returned program re-parses | 10 s/program; 102 s fit, +0.43 bpb | shipped |
| `pointer-adapt` | adaptation | payload bpb | repo **1.625 -> 1.287** (-21%); code -0.006 | the base run, no fit | yes | 34 s, 1k steps | shipped |
| `pointer-novelty` | telemetry | payload bpb | **4.11** OOD vs 1.59-1.81 in-domain (2.27x) | in-domain slice | yes | one encode pass | shipped |
| `pointer-pack` | data ops | retired ids / mismatches | 0 mismatches; retired ids never parse | none | yes | CPU | shipped |
| `struct-lm` | research | charged bpb | text **1.4732** vs 1.5685; code **1.0637** vs 1.1183 | byte-only at equal params/data/steps | yes | GPU, ~27 min, 2 seeds | prototype; the C pilot shrinks the gap |

## 4. Study paths

- **Is it exact, and what does it cost?** `codec`, `delta`, `memory`,
  `repo-memory`, `pointer-codec`, `pointer-provenance`.
- **Does it save space, and against what?** `codec` (6.3x raw),
  `delta` (56.6x with the old file), `memory` (6.5x better than gzip),
  `repo-memory` (7.2x better than per-file gzip), `log-delta` (loses to
  gzip), `pointer-codec` (loses to xz).
- **Can an agent use it today?** `memory-mcp`, `patch-guard`,
  `pointer-complete`, `pointer-novelty`.
- **Can it generate or adapt?** `pointer-complete` (sound, statements
  after a fit), `pointer-adapt` (34 s domain fit), `copy-lm` and
  `template-pack` (research).
- **Does a learned vocabulary win?** `struct-lm` (A+B pass, the C pilot
  negative; text-domain-specific, generic on code).
- **Is it a data edit?** `pointer-pack`, `template-pack` diff, `delta`.

## 5. The ledger: P0–P10

A product ships only when its acceptance gate passes on a fixed hold
with a logged seed. Every product names its user, surface, acceptance
test, and the one claim it can defend. Every claim charges the pack and
reports model weights separately.

- P1 and P6 already ship. Do not break them while building.
- A research negative is an input to P9, not a product.

### P0 — CoLib-0, the complete technique

**Status:** falsified at 20M. **Gates:** E0 + E1 + E2.

One cortex from raw bytes parses to concept events, trains, induces a
priced library, then generates and codes with the same distribution.
The definition of done: one distribution; exact encode/decode; valid
generation; pack install by a ~1.5-minute fit; E0–E2 gates; a second
seed. **Measured:** code +0.123 and text +0.127 charged bpb at 20M; the
5M code win reverses. Keep the exact products and publish the negative.

### P1 — Exact concept codec

**Status:** shipped. **Gate:** T12. **Surface:** `pointer-codec
roundtrip|encode|decode`, MCP `pointer_roundtrip`. **Measured:**
756,752 B exact, 0.620 copy, 1.7334 B/decision. **Claim:** exact
concept emission, not compression.

### P2 — Concept pack adapter

**Status:** shipped CLI; the fit passes; zero-shot fails. **Gates:**
E0 alpha, E2 full. **Surface:** `pointer-adapt`, `pointer-pack
ls|rm|diff`, `pointer-codec verify`. **Measured:** repo 1.625 -> 1.287
payload bpb (−21%), code −0.006, 34 s, both exact; charged G5: repo
1.997 -> 1.887, code 1.586 -> 1.589. **Claim:** knowledge as data:
inspectable, editable, exactly deletable.

### P3 — Provenance API

**Status:** shipped (CLI + MCP). **Gate:** E0. **Surface:**
`pointer-codec trace|generate|verify`, MCP `pointer_provenance`.
**Measured:** 436,560 tags, 148,944 copies, 0 mismatches on 756,752 B.
**Claim:** auditable generation at byte granularity, by construction.

### P4 — Constrained generation

**Status:** shipped CLI + MCP. **Gate:** E1 for full schema validity.
**Surface:** `pointer-codec complete`, `pointer-genfit`,
`pointer-gate`, `pointer.complete`, MCP `pointer_complete`.
**Measured:** every returned program re-parses; base 16/20 valid (3 with
a statement); fit 20/20 statement, 10/10 on a second set, hole 9/10;
0 tag mismatches; the fit pays +0.43 codec bpb. **Claim:** sound,
complete-by-construction generation with exact provenance; semantic
correctness is the model's ceiling.

### P5 — Fast decoder

**Status:** prototype; not productized. **Gate:** E0. A span per step
is speculative decoding without a second model; it is 11,000x slower
than zstd. Do not ship a speed claim.

### P6 — Repo memory and pack ops

**Status:** shipped (memory + pack ops). Exact searchable repo history
(`cml repo`, MCP), plus pack attach/detach/diff/rm. **Measured:** 0
mismatches on a retired pack; retired ids never parse. **Claim:** exact
memory and exact data edits.

### P7 — Arity-n concept codec

**Status:** planned; gated by E1. Templates plus typed holes; +0.077
coverage over flat copy on the repo holdout. Not productized.

### P8 — Novelty telemetry

**Status:** shipped CLI. **Gate:** E0 (calibration only).
**Surface:** `pointer-novelty`, `pointer.novelty`. **Measured:**
1.59–1.81 payload bpb in-domain vs 4.11 on enwik8 (2.27x), exact; one
seed, one pack. **Claim:** MDL accounting turned into epistemics; a
relative cost, not a probability.

### P9 — Benchmark and paper

**Status:** planned. **Gate:** E3. The technique, the gates, the
negatives, and the product claims: one benchmark with fixed splits,
two seeds, equal-compute baselines. **Claim:** a new architecture, or
a strong negative with reusable products.

### P10 — Byte-native pack LM

**Status:** prototype. **Gate:** A and B pass; the C pilot is negative.
**Surface:** `cml struct-pack`, `cml struct-lm`. **Measured:** A 5M /
32 MB code `1.2643` vs `1.3273` (charged `−0.0615`); B 20M / 14.4M
params text `1.4732` vs `1.5685` (`−0.0949`), code `1.0637` vs `1.1183`
(`−0.0531`), 2 seeds, exact. **Claim:** a learned pack vocabulary is a
charged LM win at 20M on text and code; the gap shrinks at 5x tokens, so
this is not a scale claim. The pack is text-domain-specific (`+0.0509` at
matched 32 MB); on code it is generic (`+0.0033`).

### Harvest order

| phase | ships | gate | status |
|---|---|---|---|
| now | P1 codec, P2 adapter, P3 provenance, P4 completion, P6 memory, P8 novelty | E0–E2 | shipped |
| now | P10 struct-lm prototype | A+B pass; the C pilot negative | prototype |
| E1 | P7 arity-n codec | G4 | gated |
| E3 | P9 benchmark + paper | E3 + second seed | planned |

Not in the order: P0 (falsified) and P5 (slower than zstd).

### How to harvest a product

1. Freeze the claim in one sentence.
2. Build the smallest demo that exercises it.
3. Run the acceptance test on a fixed holdout.
4. Write the report with the gate, seed, and artifact paths.
5. Ship the CLI/MCP surface and a one-page README.
6. Update the table above.

## 6. The line, measured (whole-line analysis)

The line is **an exact, attributable concept memory over an installed
pack: it codes, adapts, attributes, completes, and prices novelty with
one cortex, one pack, and one forward pass.**

The pack LM is a second, separate line: a byte-level transformer whose
vocabulary is a learned pack. It passes at 20M on text and code; the C
pilot shrinks the gap. The two lines share the pack format and the exact
span expansion.

What it is not:

- Not a quality LM *for the pointer*: parity is falsified at 20M (code
  +0.123, text +0.127); free-running diverges in ~2 events. The
  byte-native pack LM is the exception: B passes at 20M (−0.0949 text,
  −0.0531 code, 2 seeds); the C pilot shrinks the gap, so it is not a
  scale claim.
- Not compression: the pointer codec is 14.6% larger than xz and
  11,000x slower.
- Not zero-shot: a new pack still needs a fit.
- One seed everywhere.

The binding constraint is **data**, not architecture: 7.24 MB of code
and 10 MB of text. At 20M params the model memorises the split (train
0.917 vs held-out 1.589). More parameters make it worse.

The end-to-end user story (all shipped):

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

## 7. Decision

**Pursue P9 (paper + benchmark) and package the line; do not start a
new research axis.**

| option | why now | why not | verdict |
|---|---|---|---|
| **P9: paper + benchmark** | the negative is clean, the products are real, gates and seeds are recorded | needs a second seed and a baseline table | **do it** |
| **package (one `colib` CLI + docs)** | five surfaces exist; one entry point makes them usable | cosmetic if claims stay internal | **do it, after P9's numbers freeze** |
| semantic generation | the only path to a real LM claim | needs more data or a generation-trained model; a new training job, not a decoder fix | **only with new data** |
| scale sweep (30M+) | tests parity again | 7-10 MB caps it; 20M already overfits; days to confirm the negative | **no** |
| P7 holes / E1 | +0.077 coverage is on record | gated; no product without semantic generation | **no** |
| compression / speed | familiar products | 14.6% larger than xz, 11,000x slower; claims dead | **no** |

**P10 updates the decision.** The byte-native pack LM passes at 20M on
text (`−0.0949`) and code (`−0.0531`), two seeds; the C pilot shrinks
the gap, so the data axis is not a scaling law. The pack is
text-domain-specific; on code it is generic.

The one open research question worth a budget is still **data for the
pointer**: a 10x larger code corpus with the same 5.2M model, to test
whether the 5M code win (−0.121 bpb) survives once the split cannot be
memorised. One pre-registered experiment, same gates. Until then, the
line ships as an exact memory.

## 8. Reproduce a fair comparison

```bash
cd cml
uv run pytest tests -q                              # 122 tests
uv run cml delta --bench --bytes 756752 --depth 128 --hunks 20
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000 \
  --in tests/test_mcp.py
uv run cml pointer-gate --run concept-pointer-genstrip-a512-s3000 --prompts 20
uv run cml pointer-adapt --steps 1000
uv run cml pointer-novelty --in tests/test_mcp.py --baseline tests/test_mcp.py
# the pack LM (P10)
uv run cml struct-pack --corpus enwik8_100m --train-bytes 100000000 \
  --test-bytes 10000000 --units 256 --min-count 16 --out runs/a02-256-text
uv run cml struct-lm --corpus enwik8_100m \
  --pack runs/a02-256-text/artifacts/pack.bin --train-bytes 100000000 \
  --test-bytes 10000000 --d 384 --layers 8 --rope --dropout 0.1 \
  --steps 6000 --batch 32 --seq 512 --seed 0 --tag b1-text-s0
```

## 9. Gaps

- No single benchmark spans all 18; the units differ by design. The
  matrix names the unit per product.
- `copy-lm` and `template-pack` are prototypes with no shipped claim.
- `pack-doctor` is a diagnostic, not a codec.
- Pointer products need a local run; the numbers are one seed.
- `pointer-complete` has no byte-LM compile-rate baseline; the gate is
  soundness, not quality parity.
- `log-delta` and `pointer-codec` are honest negatives on compression.
- The pack LM (P10) has A+B at 2 seeds; the full C (1B) and A2/A3
  (frozen copy, BPE) are unrun.

## 10. Claims we will not make

- "Beats GPT" or any frontier-scale claim.
- A *pointer* text win before E3. The pack LM's text win is P10 at 20M
  / 90 MB; the C pilot shrinks the gap.
- A scale claim from the pack LM before the full C (1B).
- A compression ratio as the product.
- A pack install result without a LoRA baseline and wall-clock.
- A provenance claim without 100% tag coverage.
- A speed claim without equal-bpb quality.
