# Complete generation: valid by construction, statements after a fit

Status: 2026-11-30. The first probe refused because the oracle was
over-strict and the prompt was silently trimmed to empty. Both defects
are fixed: `pointer.complete` is a sound beam that prices the model's
own structural closer and breaks repeat loops. Every returned program
parses. The shipped cortex's MAP body for a header is a docstring; a
**102 s docstring-free fit** moves statement bodies from 0/20 to
**20/20**.

## What was broken

The old oracle accepted a parse or four error strings (`unexpected EOF`,
`was never closed`, `expected an indented block`, `unterminated string
literal`). Real incomplete prefixes are not in that set:

```
ast.parse(b"x = ")       -> SyntaxError("invalid syntax")
ast.parse(b"import ")    -> SyntaxError("Expected one or more names...")
ast.parse(b"x.")         -> SyntaxError("invalid syntax")
```

`complete` then trimmed the prompt to its last extendable line: `x = `
became `b""`, `import ` became `b""`. From an empty context the only
parseable proposal is blank lines, so it refused in 2 steps. The 4/4
"valid prefix" result was a scan back to the longest line prefix that
parses, mostly the prompt itself.

## The fix

- **A sound extendability oracle.** `_extendable(blob)` is true when
  `blob` parses, or when `blob + suffix` parses for a witness suffix:
  the minimal bracket/quote closer (`_closers`), plus a small statement
  and block catalog (`b"1"`, `b"pass"`, `b":\n    pass"`, ...). A true
  has an explicit witness. A false accept cannot reach the output: the
  final program is always re-parsed.
- **A complete-by-construction beam.** `complete` keeps the model's
  top-8 units and bytes, width 6, for 48 steps. At every node it prices
  the minimal structural closer with the same cortex
  (`p(closer | h)`) and emits it only if the whole program parses. It
  returns the best complete program, or an explicit refusal. Programs
  are ranked by log-probability per emitted byte, so the raw sum cannot
  favour the shortest docstring.
- **A repeat penalty.** Each unit already emitted in the last 64 steps
  costs `penalty` nats (default 0.5). This breaks the `directional_...`
  machine-gun loop that cost the base model one prompt.
- **Tags stay exact.** Contiguous `copy@offset` / `~neural` over the
  whole program; the closer competes on model log-probability and a
  program only ships when every byte of it re-parses.

## Measurement

Pre-registered gate: a complete program of at least 32 B. Held-out
`def` headers from the frozen code holdout; one 3080.

| probe | penalty | seed | set | prompts | valid 32+ B | statement |
|---|---:|---:|---:|---:|---:|---:|
| old oracle, one candidate | — | — | 0 | 20 | 0-1 | — |
| shipped cortex | 0.5 | 0 | 0 | 20 | **16** | **3** |
| gen-fit | 0.5 | 0 | 0 | 20 | **20** | **20** |
| gen-fit | 0.5 | 0 | 1 | 10 | **10** | **10** |
| gen-fit | 0.5 | 1 | 0 | 10 | **10** | **10** |

- Before the length-normalised, penalised decoder the base was 17/20
  valid at 0/20 statements; the raw sum preferred the shortest
  docstring. That row is history, not the shipped decoder.
- Every returned program parses: 16/16, 20/20, 10/10, 10/10.
- Tags contiguous; **0** copy-tag mismatches in every run.
- Every program round-trips exactly through the same codec.
- Set 1 is the first 10 prompts; the fit seed 1 run is the first 10
  prompts of set 0. Both keep the 5 min cap.
- The penalty trades one valid docstring for three statements on the
  base cortex; the fit reaches 20/20 either way.

The shipped base at penalty 0 wrote one-line docstrings:

```
def f(...):
    """Returns the name of the graph `G`"""
```

At penalty 0.5 its three statements are still docstring-heavy nonsense
(`return embedding`, `return graphs.intersection(...)`), but valid.

## The generation fit

`cml pointer-genfit` keeps the installed pack and fine-tunes the
shipped cortex on the same code corpus with module, class, and function
docstrings removed by `ast.unparse`:

| knob | value |
|---|---|
| train | 4.48 MB docstring-free code, 2.72M elements |
| steps | 3,000, batch 32, seq 256, lr 1e-4, seed 0 |
| wall time | **102 s** |
| train loss | 1.30 -> **0.79** mean (last 50 batches) |
| eval | ~10 s per program |

Examples from the fit (set 0, the prompt is the header only):

```
H = nx.relabel_nodes(G)
return single_source_dijkstra(G)
return embedding.get('version_info')
```

The fit still codes: 50,000 held-out bytes round-trip **exact** at
0.583 copy with the same pack. The docstring mode was **data**, not the
architecture: remove docs from the training text and the same cortex,
pack, and decoder write statement bodies. Semantic correctness is
untested and the names often repeat; this is statement-bearing code,
not correct code.

## Hole completion

The same fit model on a stricter prompt: 10 held-out functions with the
last body statement removed. The prompt is the real function prefix;
`complete` writes the missing statement.

| prompts | valid | new statement |
|---:|---:|---:|
| 10 | **10** | **9** |

Examples (`lines = ['']`, `return (float('inf'))`,
`return [list(reversed(G))]`) are structurally right for the real
context. One case closed the block as `else:\n    return` without a
value; it parses but adds no statement. 259 s.

## The honest state

The architecture generates a valid, exact, attributable program for
16/20 prompts with the shipped cortex (3/20 with a statement) and for
**20/20** after a 102 s data fit. Definition of done #3 — generation of
valid code with byte-level provenance — holds under a constrained
decoder. Free-running still diverges from a real parse in ~2 elements
(top-1 next-element accuracy 0.484), and the equal-quality claim stays
falsified at 20M. The decoder is complete; a small fit moves the body
distribution; semantic correctness remains the ceiling.

Scheduled sampling (2k steps) moved free-running agreement 1.5 -> 3.0
elements and raised teacher-forced loss to 2.5. Docstring removal is
the lever that works.

## What ships

- `pointer.complete`: best valid program or an explicit refusal; every
  byte tagged.
- `cml pointer-codec complete`: the CLI surface (`--penalty` included).
- `cml pointer-genfit`: the 102 s statement-body fit.
- MCP `pointer_complete`: the same decode for the agent surface.
- `test_pointer_extendable_prefixes`, `test_pointer_closers`,
  `test_strip_docstrings`, and the soundness test, which checks tags.

## Reproduce

```bash
cd cml
uv run cml pointer-codec complete --prompt 'def f(x):' \
  --run concept-pointer-code-a512-s8000
uv run cml pointer-genfit --steps 3000
uv run python - <<'PY'
import ast, random, cml, pointer
run = cml.RUNS / "concept-pointer-genstrip-a512-s3000"
pc = pointer.PointerCodec(*pointer.load_run(run)[:2])
lines = [x for x in cml.code_corpus().test.split(b"\n") if x.startswith(b"def ")]
random.Random(0).shuffle(lines)
progs = [pointer.complete(pc, x + b"\n    ") for x in lines[:20]]
print(sum(ast.parse(p["program"]) is not None for p in progs if p["ok"]))
PY
```
