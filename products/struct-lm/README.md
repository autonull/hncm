# Struct LM: a byte-native LM with a learned pack vocabulary

A byte-level transformer whose token vocabulary is a pack: exact spans
plus 256 byte tokens. The pack is induced on the domain's train split,
the LM trains on the parsed stream, and every span token expands exactly.

This is the **quality** surface, not a codec. Two rungs pass, and a
third is a negative pilot:

| rung | unit | pack | byte | charged |
|---|---|---|---:|---:|---:|
| A: 5M / 32 MB code | bpb | 1.2643 | 1.3273 | **−0.0615** |
| B: 20M / 90 MB text | bpb | 1.4732 | 1.5685 | **−0.0949** |
| B: 20M / 32 MB code | bpb | 1.0637 | 1.1183 | **−0.0531** |
| pack 1,024 spans, 90 MB text | bpb | 1.4542 / 1.4542 | 1.5685 / 1.5595 | **−0.1123 / −0.1033** |
| pack 4,096 spans, 90 MB text | bpb | 1.4542 | 1.5685 | −0.1063 |
| C: 250M tok text | bpb | 1.3436 | 1.4144 | −0.0704 |
| C: 500M tok text | bpb | 1.2821 | 1.3396 | −0.0571 |

**Pack size is a lever that saturates.** At 20M / 90 MB text, 2 seeds:
256 spans `1.4732/1.4661` (charged mean −0.0940), 1,024 spans
`1.4542/1.4542` (charged −0.1123/−0.1033, mean **−0.1078**); the extra
17.6 KB buys `−0.0138` charged. 4,096 spans is also `1.4542` (equal
payload), but its 89.7 KB charges `+0.0080`, so charged `−0.1063` —
worse. The ladder saturates at 1,024; the seed spread is under 0.001.
Packs are nested: the 256 pack is exactly the first 256 entries of the
1,024 pack.

A and B are two seeds; every report round-trips its test digest exactly.
The `d384 l8` preset is 14.4M params, not the nominal 20M.

## Build

```bash
uv run cml struct-pack --corpus enwik8_100m --train-bytes 100000000 \
  --test-bytes 10000000 --units 256 --min-count 16 --out runs/a02-256-text
uv run cml struct-lm --corpus enwik8_100m \
  --pack runs/a02-256-text/artifacts/pack.bin --train-bytes 100000000 \
  --test-bytes 10000000 --d 384 --layers 8 --rope --dropout 0.1 \
  --steps 6000 --batch 32 --seq 512 --seed 0 --tag b1-text-s0
uv run cml struct-lm --corpus enwik8_100m --byte-only \
  --train-bytes 100000000 --test-bytes 10000000 --d 384 --layers 8 \
  --rope --dropout 0.1 --steps 6000 --batch 32 --seq 512 --seed 0 \
  --tag b0-text-s0
```

`struct-pack` holds out the tail (caps at 10%) and induces the pack on the
train split. `struct-lm --corpus` trains on that split. The byte-only arm
is the matched control; it uses the same data and steps.

## Install into a byte-only run

The N1 install: seed the span rows from the mean of their constituent
byte rows, copy the trunk, then fit.

```bash
uv run cml struct-lm --pack runs/a02-256-text/artifacts/pack.bin \
  --init runs/struct-lm-a0-byte-s0 --steps 5000 --seed 0 \
  --tag n1-install-5k-s0
```

A 1k-step fit fails (`1.3654` vs `1.3273`); a 1k frozen-trunk selector
fit is worse (`1.6598`); a **5k-step fit passes**: `1.2400/1.2434`
charged, i.e. 133-140% of the trained gain. The install costs ~90-110 s,
not 34 s.

This is a **plasticity axis** (writable ψ on frozen θ), not a weight
preprocessor: under `--freeze-trunk` only the embedding/head is writable.
`freeze_trunk()` enforces the frozen-θ contract, and a test pins that
`tok.weight` is the only trainable parameter. A 5k selector fit is the
pure-plasticity test; it must start from the 20M byte base
(`runs/struct-lm-b0-text-s0`), not the 5M one.

## Honest limits

- The pack is **text-domain-specific**: at matched 32 MB induction it
  beats the code pack by `0.0509` on text and by `0.0033` on code
  (generic). The 90 MB text pack's code gain was induction size.
- The 5M / 9 MB text arm **loses** (`+0.0158`); the reversal is
  parameter-scale dependent.
- The C curve **erodes** the gap: `−0.0949 → −0.0704 → −0.0571` at 1 /
  2.5 / 5.5 epochs; the erosion slows but does not reverse. The full C
  (1B) is unrun; the paper is A+B.
- A2 (frozen copy) and A3 (BPE) are not run; `bpe-lm` does not exist.
- One seed at C; A and B have two.

Identity cards: [`IDENTITY.md`](IDENTITY.md) — the equation, deviations,
limits, and verification level of every primitive; the resource vector;
and the Computronium ideas that were rejected.

## Evaluate
- **Unit:** charged bpb on fixed held-out text/code at equal params.
- **Acceptance:** charged ≤ byte −0.03 on code, −0.01 on text, 2 seeds,
  exact round-trip.
- **Baseline:** the byte-only control at the same params, data, and steps.
- **Cost:** A ~14 min, B ~27 min on one 3080; C curve ~17/34/68 min.
- **Resource vector:** writable ψ ~786 KB (the 512×384 embedding/head,
  0.2M params); frozen θ ~14.2M params; pack 4.7–6 KB.
- **Fair read:** A+B pass; the C curve is negative; this is not a scale
  claim.
- **Evidence:** `cml/reports/STRUCT-LMpack-256.md`,
  `STRUCT-LMb1-text-s0.md`, `STRUCT-LMb1-code-s0.md`,
  `STRUCT-LMc1-text-500m-s0.md`, `STRUCT-LMx-text32-on-text-s0.md`.
