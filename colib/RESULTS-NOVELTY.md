# P8 — novelty telemetry: the codec prices its own out-of-depth

Status: 2026-11-30. Shipped CLI and library function. One 512 run, one
seed, 50 KB slices. The exact codec's own payload cost separates
in-domain code from enwik8 text by **2.3×**, and every slice still
round-trips exactly.

## What it is

The pack and the cortex already price every byte to encode a file. That
price is a distance from the installed domain:

```
payload_bpb = 8 × frame / bytes     (the codec's own cost)
copy_fraction = verified span bytes / bytes
ratio = payload_bpb(data) / payload_bpb(baseline)
```

No classifier, no new training, no second model. The signal costs one
encode pass, which the product already runs to prove exactness.

## Measurement

Shipped run `concept-pointer-code-a512-s8000`, 50 KB slices:

| slice | payload bpb | copy | exact | ratio vs code |
|---|---:|---:|---|---:|
| code (in-domain) | **1.813** | 0.583 | yes | 1.000 |
| repo `.py` (in-domain) | **1.590** | 0.617 | yes | 0.877 |
| enwik8 text (OOD) | **4.114** | 0.491 | yes | **2.268** |

The code corpus and the repo are both in the pack's training domain;
enwik8 is a different modality. The 2.27× ratio is the product signal:
text is out of the installed domain, and the codec says so before any
downstream task.

## Surface

```bash
cml pointer-novelty --run concept-pointer-code-a512-s8000 \
  --in path/to/file --baseline path/to/in-domain/file
```

JSON: `bytes`, `frame`, `exact`, `copy_fraction`, `payload_bpb`,
`baseline_bpb`, `ratio`. `pointer.novelty(pc, data, baseline)` is the
library form. A non-exact round-trip returns exit 1; the score never
trades away the audit.

## Honest limits

- One suite, one seed, one pack. The ratio is not a calibrated
  probability; it is a relative cost. Calibrate per installed pack.
- The signal is domain distance, not quality or safety.
- `copy_fraction` alone separates weakly (0.49 vs 0.58); the payload
  cost is the useful part.
- The product is useful only where exactness matters; a zstd+gzip
  baseline would flag OOD cheaper but without attribution.

## Reproduce

```python
import cml, pointer
m, lex, _ = pointer.load_run(cml.RUNS / "concept-pointer-code-a512-s8000")
pc = pointer.PointerCodec(m, lex)
for name, data in (
    ("code", cml.code_corpus().test[:50_000]),
    ("repo", cml.repo_corpus().test[:50_000]),
    ("enwik8", cml.enwik8_corpus().test[:50_000]),
):
    r = pointer.novelty(pc, data)
    print(name, round(r["payload_bpb"], 3), r["exact"])
```
