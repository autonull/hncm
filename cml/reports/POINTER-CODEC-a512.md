# The pointer codec, 512-unit pack

Status: 2026-11-29. T12 shipped. The installed 512 pack is the product
pointer codec, exposed by the CLI and the MCP.

## TL;DR

| gate | target | measured | |
|---|---|---:|---|
| held-out code round-trip | exact | 756,752 B exact | pass |
| copy fraction | >= 0.617 | **0.620** | pass |
| B/decision | <= 1.733 | **1.7334** | pass at 3 dp |

Frame: 152,156 B for 756,752 B, 436,560 decisions, 148,944 spans.

The full-frame copy counts every emitted span, including the first
element of each 256-element window. `eval_topk` excludes those targets,
so its 0.6173 target coverage is slightly below the 0.6199 frame copy.
Both clear the gate.

## Command

```bash
cd cml && uv run cml pointer-codec roundtrip \
  --run concept-pointer-code-a512-s8000 --min-copy 0.617 --max-bpd 1.734
```

The codec reads an installed run: `model.pt`, `lexicon.bin`, and
`metrics.json`. The held-out slice comes from the run's corpus SHA, so a
corpus mismatch refuses. `--in` overrides the slice with one file.

Encode and decode are separate, exact by construction:

```bash
uv run cml pointer-codec encode --run concept-pointer-code-a512-s8000 \
  --in file.py --out file.pointer
uv run cml pointer-codec decode --run concept-pointer-code-a512-s8000 \
  --in file.pointer --out file.py
```

The decoder decodes all windows; the byte length is optional.

## MCP

```bash
uv run cml mcp --index <repo-index> --run runs/concept-pointer-code-a512-s8000
```

The `pointer_roundtrip` tool takes `run`, `path`, and `version`. It
returns the exact flag, frame bytes, copy fraction, decisions, and
B/decision for one indexed file. It is a separate tool: the Template
Pack path (`concept_roundtrip`) is unchanged.

## Provenance

- run: `runs/concept-pointer-code-a512-s8000` (local, gitignored)
- model sha256: `42bad3bfb7e0b80a66714fef90b8ba087d5150929ee2a2b9fa6a8c0eea8e9c10`
- lexicon sha256: `e7d0514bc7db62d5342f1d8595c948b96c8bfe738add1e69d438f87bcf93cb4d`
- corpus: `cml.code_corpus()`, train SHA `10156c32…`, 756,752 held-out B
- the training recipe is in `TODO14.md`, section 5

The numbers are one seed, one run. The next screen is T13: fit a 512
pack on the repo train and repeat this measurement on the repo holdout.
