# `pointer-codec` — exact span codec over an installed pack

Encode a file to the arithmetic code of its parse, then restore it
**bit-for-bit**. One 5.2M cortex, one 512-unit pack, no tokenizer.

```bash
uv run cml pointer-codec encode --run concept-pointer-code-a512-s8000 \
  --in src.py --out src.cmlp
uv run cml pointer-codec decode --run concept-pointer-code-a512-s8000 \
  --in src.cmlp --out src.py
uv run cml pointer-codec verify --run concept-pointer-code-a512-s8000 \
  --in src.py
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000 \
  --in src.py --min-copy 0.617 --max-bpd 1.734
```

## Numbers

Held-out code, 756,752 B: **0.620 copy**, **1.7334 B/decision**,
round-trip **exact**. The frame is **14.6% larger than `xz -9e`** and
the codec is ~11,000x slower than zstd.

## Honest claim

An **audit codec**: exact, attributable span emission. It is not a
compressor. Do not sell it on size or speed.

## Run

The run (`runs/concept-pointer-code-a512-s8000`, 20 MB + 5.9 KB pack)
is local and gitignored. The recipe is in `colib/README.md` §7 and
`TODO14.md` §5; `runs/` is not shipped.

## Not this product

- Compression: xz wins.
- Zero-shot pack install: a new pack needs a fit (`pointer-adapt`).
- Generation: `pointer-complete`.

Evidence: `colib/RESULTS-1H.md`, `colib/RESULTS-CODE-20M.md`,
`colib/reports/POINTER-CODEC-a512.md` under `cml/`.

## Evaluate
- **Unit:** payload bpb, copy, B/decision on 756,752 B.
- **Acceptance:** exact; 0.620 copy at 1.7334 B/decision (`--min-copy 0.617 --max-bpd 1.734`).
- **Baseline:** raw; `xz -9e` is 14.6% smaller; the codec is not a compressor.
- **Cost:** 5.2M cortex + 5.9 KB pack; local run; one seed.
- **Fair read:** an audit codec; do not compare it to xz on size or speed.
- **Evidence:** `colib/RESULTS-NORTHSTAR.md`, `cml/reports/POINTER-CODEC-a512.md`.
