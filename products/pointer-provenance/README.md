# `pointer-provenance` — every emitted byte is attributable

Decode a file and tag every byte `copy@pack-offset` or `~neural`. Every
`copy@` tag resolves into the installed pack.

```bash
uv run cml pointer-codec trace --run concept-pointer-code-a512-s8000 \
  --in src.py --limit 20
```

MCP: `pointer_provenance` (needs `--run` and `--index`).

## Numbers

756,752 B held-out code: **436,560 tags**, **148,944 copies**, **0
mismatches** against the pack blob. Tags are contiguous over the file.

## Honest claim

An audit trail, not a classifier. A tag says where the bytes came from,
not whether the code is good.

## Not this product

- Generation: `pointer-complete`.
- Compression: the codec is not one.
- Tamper detection: a SHA check verifies the round-trip, not a
  signature.

Evidence: `colib/RESULTS-NORTHSTAR.md`, `cml/reports/POINTER-CODEC-a512.md`.

## Evaluate
- **Unit:** tags and mismatches on 756,752 B.
- **Acceptance:** 436,560 tags, 148,944 copies, **0** mismatches; contiguous tags.
- **Baseline:** none; it is an audit over the encode pass.
- **Cost:** one decode pass; no extra model.
- **Fair read:** an audit trail, not a classifier.
- **Evidence:** `colib/RESULTS-NORTHSTAR.md`.
