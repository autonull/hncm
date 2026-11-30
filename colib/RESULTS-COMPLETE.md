# Complete generation: negated at 5.2M

Status: 2026-11-30. The 4/4 "valid prefix" result is not a complete
program. With a parser oracle in the decode loop, a complete program of
at least 32 B does not come out. A complete byte-level LM needs a
generation-trained model; this artifact is a codec.

## What was tested

| probe | prompts | complete programs | note |
|---|---:|---:|---|
| free sample, 256 B | 32 | 0 | `RESULTS-GATES.md` |
| copy-first sample, 256 B | 8 | 0 | spans only, invalid |
| line-trim + closer | 23 | 1 | 7 B of model output kept |
| parser oracle, 32+ B | 20 | 0-1 | every accepted result parses |

The "4/4 valid prefixes at T=0.8, 10-537 B" was a scan back to the
longest *line prefix* that parses. That prefix is mostly the prompt
itself. It is not generated code.

## Why the oracle does not save it

`ast.parse` says only "complete" or a message. The messages
`unexpected EOF`, `was never closed`, `expected an indented block`, and
`unterminated string literal` mean the prefix is still extendable;
everything else is a dead end. With that filter, the model's top-8
candidates at each step almost always hit a dead end within 10 steps.
The model does not know the next valid token often enough.

`pointer.complete(pc, prompt, nbytes)` implements the sound part:
every returned program parses, else it refuses. It is guaranteed by
`test_pointer_complete_is_sound`. It is sound, not complete.

## What "make it a complete LM" needs

A model trained on its own valid generations, at a scale where the
next-valid-token rate is high. The current run is teacher-forced code
bpb training on 7.24 MB. A generation fine-tune, or a larger model,
is a new training job. It is not reachable from the shipped weights.

## What ships

- `pointer.complete`: sound constrained completion, refusal otherwise.
  Never returns an invalid program.
- The exact codec, attribution, and pack adaptation from
  `RESULTS-NORTHSTAR.md`.

The north star's memory half is proven. Its generative half is not.
That is the honest state, and no decoder trick changes it.
