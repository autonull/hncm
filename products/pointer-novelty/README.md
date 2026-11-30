# `pointer-novelty` — the exact codec prices out-of-depth input

Encode a file with the installed pack and report its own cost and copy
fraction. A relative novelty score, not a classifier.

```bash
uv run cml pointer-novelty --run concept-pointer-code-a512-s8000 \
  --in file.py --baseline in_domain.py
```

JSON: `payload_bpb`, `copy_fraction`, `baseline_bpb`, `ratio`,
`exact`. Library: `pointer.novelty`.

## Numbers

50 KB slices, one seed: code **1.813** bpb, repo **1.590**, enwik8 text
**4.114**; ratios 1.000 / 0.877 / **2.268**; every slice exact.

## Honest claim

A relative cost with an exact audit, not a calibrated probability.
Calibrate per pack; one suite; one seed.

## Not this product

- Quality or safety classification.
- Cheap OOD detection without exactness: zstd is faster and smaller, but
  it gives no attribution.

Evidence: `colib/RESULTS-NOVELTY.md`.
