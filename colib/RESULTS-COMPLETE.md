# Complete generation: sound, and now complete at 5.2M

Status: 2026-11-30. The first probe refused because the oracle was
over-strict and the prompt was silently trimmed to empty. Both defects
are fixed. `pointer.complete` is now a beam that prices the model's own
structural closer: every returned program parses, for 17-18 of 20
held-out headers on two model seeds. The bodies are mostly
docstrings: complete validity, almost no statement.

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
  returns the highest-scoring complete program, or an explicit refusal.
  Tags stay exact: contiguous `copy@offset` / `~neural` over the whole
  program.

The closer is not a formatter appended after the fact: it competes on
model log-probability, and a program only ships when every byte of it
re-parses.

## Measurement

Pre-registered gate: a complete program of at least 32 B. 20 held-out
`def` headers from the frozen code holdout; 238.6 s, 241.0 s, and
253.1 s on one 3080.

| probe | model seed | prompt set | valid 32+ B | non-docstring |
|---|---:|---:|---:|---:|
| old oracle, one candidate | 0 | 0 | 0-1 | — |
| new oracle + beam + close | 0 | 0 | **17** | **0** |
| new oracle + beam + close | 0 | 1 | **18** | **1** |
| new oracle + beam + close | 1 | 0 | **17** | **1** |

- Every returned program parses: 17/17, 18/18, 17/17.
- Tags are contiguous over every program; **0** copy-tag mismatches in
  all three runs.
- Every program round-trips exactly through the same codec.
- The gate is stable across the model seed; the prompt set moves ±1.

The set-0 completions are one-line docstrings:

```
def f(...):
    """Returns the name of the graph `G`"""
```

The model does write real code for some prompts. `def f(x):` (no line
break) returns `def f(x): return ctx.convert(x)/ctx.info(f(f(f(x))))`,
43 B, exact, attributed. On this fixed holdout the MAP body is docs.

## The honest state

The architecture now generates a valid, exact, attributable program for
17-18/20 prompts on two model seeds. Definition of done #3 — generation of valid code with
byte-level provenance — holds under a constrained decoder. It is not a
quality result: 0/20 bodies carry a statement. Free-running still
diverges from a real parse in ~2 elements (top-1 next-element accuracy
0.484), and the equal-quality claim stays falsified at 20M. The decoder
is complete; the model's semantics are the ceiling.

A generation fine-tune (scheduled sampling, 2k steps, 1e-4) moved
free-running agreement 1.5 -> 3.0 elements and raised teacher-forced
loss to 2.5. That is not a fix. Semantic generation needs a model
trained for it at scale, not a decoder trick.

## What ships

- `pointer.complete`: highest-scoring valid program or an explicit
  refusal; every byte tagged.
- `cml pointer-codec complete`: the CLI surface.
- `test_pointer_extendable_prefixes`, `test_pointer_closers`, and the
  soundness test, which now checks the tag stream.

## Reproduce

```bash
cd cml
uv run cml pointer-codec complete --prompt 'def f(x):' \
  --run concept-pointer-code-a512-s8000
uv run python - <<'PY'
import ast, random, cml, pointer
run = cml.RUNS / "concept-pointer-code-a512-s8000"
pc = pointer.PointerCodec(*pointer.load_run(run)[:2])
lines = [x for x in cml.code_corpus().test.split(b"\n") if x.startswith(b"def ")]
random.Random(0).shuffle(lines)
progs = [pointer.complete(pc, x + b"\n    ") for x in lines[:20]]
print(sum(ast.parse(p["program"]) is not None for p in progs if p["ok"]))
PY
```
