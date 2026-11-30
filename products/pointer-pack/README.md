# `pointer-pack` — the pack is data

List, retire, and diff the installed units as data. A retired unit keeps
its id and embedding; the parser can never emit it.

```bash
uv run cml pointer-pack ls   --run concept-pointer-code-a512-s8000
uv run cml pointer-pack rm   --run concept-pointer-code-a512-s8000 \
  --unit 3 --unit 4 --out d
uv run cml pointer-pack diff --a concept-pointer-code-a512-s8000 --b d
uv run cml pointer-codec verify --run d --in tests/test_mcp.py
```

## Numbers

A retired pack verifies exact with **0 mismatches**; the retired ids
never appear in the parse. `diff` reports `retired: [3, 4]`, nothing
added or removed. Attribution after deletion: 6,191 spans, 0 mismatches.

## Honest claim

Deleting a concept is a data edit, not a retrain. The pack is
inspectable and versionable.

## Not this product

- A compressor: the pack is small next to the model and does not fix
  the frame cost.
- Zero-shot install: fit first (`pointer-adapt`).

Evidence: `colib/RESULTS-NORTHSTAR.md`, `../PRODUCTS.md` (P6).

## Evaluate
- **Unit:** retired ids and tag mismatches.
- **Acceptance:** retired ids never parse; exact round-trip; 0 mismatches.
- **Baseline:** the full pack; diff reports added/removed/retired.
- **Cost:** CPU; no retrain.
- **Fair read:** a data edit; it does not fix the frame cost.
- **Evidence:** `colib/RESULTS-NORTHSTAR.md`, `PRODUCTS.md` (P6).
