# Evaluate the products fairly, in one place

Status: 2026-11-30. This is the entry point for studying the
collection. Each product has a sheet with commands, numbers, and an
`Evaluate` block. This page defines the fair-comparison rules and the
whole matrix; `PRODUCTS.md` holds the gates and claims, `HARVEST.md`
holds the decision.

## Rules for a fair read

1. **Read the unit before the number.** The collection mixes payload
   bpb, a chain/raw ratio, byte-exactness, wall time, and valid-program
   counts. A ratio is not comparable to a bpb.
2. **Exactness is a gate, not a bonus.** "Exact" means a byte-for-byte
   round-trip with SHA-256. A size instrument is not exact.
3. **Name the baseline.** Raw bytes, one gzip, gzip over the
   concatenation, `xz -9e`, an empty pack, and the product's own base
   run are different baselines. Where no baseline exists, the sheet says
   "not measured".
4. **Fixed holdouts and seeds.** The codec/delta arm is the pinned
   756,752 B slice, sha `1ccd9ffc7f68`. Memory is 5 files / 1,823
   versions. Repo memory is 80 files / 1,320 versions. The pointer
   generation gate is 20 held-out headers, seed 0. Novelty is 50 KB,
   one seed. A second seed is named where it exists.
5. **Costs are per machine.** "CPU" means no model and no training.
   Pointer products need a 5.2M run (20 MB) plus a 5.9 KB pack; the run
   is local and gitignored. One 3080 is the reference GPU.
6. **A negative is a result.** `log-delta` loses to gzip on real logs;
   `pointer-codec` is larger than xz. Do not rank them as compression.
7. **Do not tune on the test.** The holdouts are frozen; a new number
   needs a new pre-registered run.

## The matrix

| product | kind | unit | measured | baseline | exact | cost | status |
|---|---|---|---|---|---|---|---|
| `codec` | codec | payload bpb | 1.266 bpb, **6.3x** | raw; priced LZ 0.852 is a size instrument | yes (exact arm) | 19.5M model, installed once | shipped |
| `delta` | codec | payload bpb | 0.141 bpb, **56.6x** (2% in 20 hunks); 0.287, 27.8x | raw new | yes | CPU | shipped |
| `memory` | history | chain/raw | **40.0x** over 1,823 versions | gzip 6.1x (chain 6.5x better) | yes | CPU, ~2 min encode+decode | shipped |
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

## Study paths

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
- **Is it a data edit?** `pointer-pack`, `template-pack` diff, `delta`.

## Reproduce a fair comparison

```bash
cd cml
uv run pytest tests -q                              # 120 tests
uv run cml delta --bench --bytes 756752 --depth 128 --hunks 20
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000 \
  --in tests/test_mcp.py
uv run cml pointer-gate --run concept-pointer-genstrip-a512-s3000 --prompts 20
uv run cml pointer-adapt --steps 1000
uv run cml pointer-novelty --in tests/test_mcp.py --baseline tests/test_mcp.py
```

## Collection gaps

- No single benchmark spans all 17; the units differ by design. The
  matrix names the unit per product.
- `copy-lm` and `template-pack` are prototypes with no shipped claim.
- `pack-doctor` is a diagnostic, not a codec.
- Pointer products need a local run; the numbers are one seed.
- `pointer-complete` has no byte-LM compile-rate baseline; the gate is
  soundness, not quality parity.
- `log-delta` and `pointer-codec` are honest negatives on compression.

Each sheet ends with an `Evaluate` block: unit, acceptance, baseline,
cost, fair read, evidence.
