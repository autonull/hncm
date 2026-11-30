# North star, measured: one cortex, two duties, pack-sized adaptation

Status: 2026-11-30. Proof from shipped weights only. No training, no
sweep. Wall time **37 s** on one 3080.

The north star (`README.md` §0): a byte-level model whose vocabulary is
an exact, installable concept library — one distribution that both
codes and generates, with every emitted byte attributable, and domain
adaptation paid as a pack plus a short fit.

Each clause below is measured, not asserted.

## Clause 1 — one cortex, two duties

Same weights, same library, `colib-joint-a512-q512-s8000`, one process.

| duty | bytes | result |
|---|---:|---|
| A: exact codec | 200,000 held-out code | frame 43,031 B, copy **0.6269**, round-trip **exact** |
| B: generate | 256 | 256/256 bytes tagged, 40 copy spans, 200 spans |

Duty A compresses and verifies. Duty B samples and tags. Both come from
one forward pass over one installed pack; no second model, no
tokenizer, no retrain.

## Clause 2 — every byte attributable

| check | value |
|---|---:|
| spans tagged | 113,697 |
| tags contiguous over the slice | yes |
| `copy@offset` resolved into the pack | 0 mismatches |
| copy-tagged bytes | 0.6269 of output |

The audit is mechanical: each `copy@` tag is a byte range checked
against the installed pack blob. Zero mismatches on 200,000 B. The full
756,752 B slice was checked separately: 436,560 tags, 148,944 copies,
0 mismatches (`cml/reports/POINTER-CODEC-a512.md`).

## Clause 3 — adaptation is a pack plus a short fit

`colib-mix75-1k-q512`: 1,000 steps of 75:25 source replay, ~90 s.

| target | base | after fit | exact |
|---|---:|---:|---|
| code (source) | 1.586 | **1.5886** | yes |
| repo (new pack) | 1.997 | **1.8871** | yes |

A new domain costs a 5,922 B pack and 1,000 steps. The source moves
0.003; the target improves 0.110. That is pack-sized adaptation, not a
model run. LoRA r8 at the same wall time reaches repo 2.264: it does
not adapt the target.

## Clause 4 — the pack is editable, and deletion is exact

The pack is the lexicon, so pack ops are data ops. Verified on the
shipped 512 run:

```
cml pointer-pack rm   --run concept-pointer-code-a512-s8000 --unit 3 --unit 4 --out d
cml pointer-pack diff --a concept-pointer-code-a512-s8000 --b d
cml pointer-codec verify --run d --in tests/test_mcp.py --device cpu
```

| check | result |
|---|---|
| retired ids appear in the parse | **none** |
| diff | `retired: [3, 4]`, nothing added or removed |
| retired pack round-trip | **exact** |
| attribution after deletion | 6,191 spans, 0 mismatches |

Retirement keeps ids and embeddings, so the cortex keeps working; the
parser can no longer emit the concept. Deleting a concept is a data
edit, not a retrain.

## What this does and does not prove

**Proven.** The library is data; one cortex serves both duties; every
emitted byte resolves; a new pack is absorbed in 90 s with exactness
intact; a concept is retired by editing data and the codec stays exact.

**Not proven.** Quality parity. At 20M params the same architecture
loses to a byte trunk on code (+0.123 charged) and text (+0.127).
Free generation parses 2/32 and diverges from a real parse in ~2
elements. The constrained completer (`pointer.complete`) now returns a
valid, exact, attributed MAP program for 16/20 held-out headers
(3/20 with a statement); a 102 s docstring-free fit moves statement
bodies to 20/20 (`RESULTS-COMPLETE.md`). Semantic correctness is
untested. The memory half and the constrained generative duty are real
and shipped. The quality half is falsified at 7–10 MB of training data (`RESULTS-CODE-20M.md`,
`RESULTS-TEXT.md`).

That is the honest state: an exact, installable, attributable concept
memory with a proven adaptation path and an unproven generative core.

## Reproduce

```bash
cd cml
uv run python - <<'PY'
import cml, codec, pointer, json
data = cml.code_corpus().test[:200_000]
run = cml.RUNS / "colib-joint-a512-q512-s8000"
m = pointer.load_model(run / "model.pt")
lex = codec.Lexicon.from_blob((run / "lexicon.bin").read_bytes())
pc = pointer.PointerCodec(m, lex)
print(pointer.provenance(pc, data)["copy_fraction"])
print(pc.continuation(b"def solve(n):", 256, 0, temperature=0.8)[1][:3])
print(json.loads((cml.RUNS / "colib-mix75-1k-q512" / "metrics.json").read_text()))
PY
```
