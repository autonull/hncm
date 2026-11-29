# Structural LM: pack-token generation

`cml struct-lm` trains a causal transformer on the **full parsed stream**:
pack spans become tokens, unmatched bytes stay byte tokens. The model
predicts every next token, so it trains and generates end-to-end. A span
token expands deterministically to its bytes, so every sample decodes to
text.

Common: 756,752 B test, 10,000 steps unless noted, batch 32, seq 256,
seed 0, prompt `def `, 240 new tokens.

## Variants

| variant | data | head | params | val bits/token | val bits/byte | seconds |
|---|---:|---|---:|---:|---:|---:|
| bytes (control) | 32 MB | flat | 4,864,000 | 1.3273 | 1.3273 | 228 |
| bytes, epoch-matched | 48 MB | flat, d256, 20k | 4,864,000 | 1.2619 | 1.2619 | 339 |
| pack-256 | 32 MB | flat | 4,929,536 | 1.8097 | 1.2643 | 194 |
| pack-1,024 | 32 MB | flat | 5,126,144 | 2.3389 | 1.2353 | 447 |
| pack-1,024 | 32 MB | factor | 5,454,336 | 2.3672 | 1.2502 | 251 |
| pack-1,024 | 32 MB | modern | 5,102,848 | — | 1.2487 | 242 |
| pack-1,024 | 32 MB | flat, seq 512, 5k | 5,191,680 | 2.4135 | 1.2747 | 158 |
| pack-1,024 | 48 MB | flat | 5,126,144 | 2.3531 | 1.2428 | 165 |
| pack-1,024 | 32 MB | flat, d384 | 14,774,016 | 2.2010 | 1.1625 | 306 |
| pack-1,024 | 48 MB | flat, d384 | 14,774,016 | 2.1790 | 1.1508 | 295 |
| pack-1,024 | 48 MB | flat, d384, 20k, drop 0.1 | 14,774,016 | 2.0563 | 1.0860 | 619 |
| pack-1,024 | 48 MB | RoPE, d384, 20k, drop 0.1 | 14,774,016 | 1.9976 | 1.0550 | 828 |
| pack-1,024 | 48 MB | RoPE, d512, 20k, drop 0.1 | 32,159,744 | 1.9712 | **1.0411** | 1,253 |
| pack-1,024 | 48 MB | flat, d512 | 32,290,816 | 2.1033 | 1.1109 | 519 |
| **pack-1,024** | **48 MB** | **flat, d512, 20k, drop 0.1** | **32,290,816** | **1.9805** | **1.0460** | **1,084** |
| pack-1,024 | 48 MB | flat, d640 | 60,035,840 | 2.0937 | 1.1058 | 1,010 |

## Samples

`d384 × 8, 48 MB, 20k, dropout 0.1`:

```text
def integrate(expr, **kwargs):
        if isinstance(expr, Expr):
            return expr
        # TODO: Avoid chain.  It creates a few bw_graph with expression
        # centers of the exact integrand by making a limitation sign
        expr, reversed, chain, sign, index = _reversed_expr(expr, **kwargs)
        # ODE: The integrand hint is chained by the provided expr.
        # TODO: add a limitation should always be replaced with
```

`d512 × 10, 48 MB, 20k, dropout 0.1 + RoPE`:

```text
def __getattr__(
        self,
        name: str,
        filename: str | None = None,
        formatter: str | None = None,
        attr_name: str | None = None,
    ) -> tuple[str, str | None, str]:
        """Iterate over the attributes of the given file.
```

## Read

- **The architecture works end-to-end**: train, sample, expand spans, decode.
  Artifacts: `runs/struct-lm-<tag>/` (`model.pt`, `config.json`,
  `sample.txt`).
- The pack vocabulary beats the byte control at equal steps: 1.2643/1.2353
  vs 1.3273 at ~5M params. The pack stream uses 1.45–1.90 B/token.
- **Dropout unlocks longer training.** At d384 on 48 MB:
  10k 1.1508 → 20k + drop 0.1 **1.0860** (−5.6%). Without dropout,
  20k at d384/32 MB overfit (1.2353).
- **RoPE beats learned positions** at the same recipe: d384
  1.0860 → **1.0550** (−2.9%), at +34% time. At d512 the gain is smaller
  (1.0460 → **1.0411**, −0.5%) at +16% time, so the best recipe is
  d512 + 20k + drop 0.1 + RoPE.
- **The vocabulary advantage is real but modest under matched epochs**:
  pack d256 1.2428 (3.3 epochs) vs byte d256 1.2619 (3.4 epochs) —
  +1.5%, not the 5–7% seen at equal steps.
- **Capacity plus regularization is the best recipe**: d512, 48 MB, 20k,
  drop 0.1 + RoPE → **1.0411**. Width alone is not: d640/10k (1.1058) is
  worse than d512/20k+drop at 2× the parameters.
- Factor and modern heads are ~1–2% worse but ~40% faster; seq 512 at half
  the updates is worse. Keep the flat/standard block for quality.
- The arithmetic bitstream is `CMLZ.md`: struct payload 1.2217 on a 64 KiB
  slice vs 1.2157 model; full-test payload ~1.047, exact round-trip.
- Remaining: a byte control matched on epochs.
- The generative model predicts literals itself, so its bits/byte is higher
  than the compression lower bound (`literal-lm`, 0.9446 event+literal).
  The self-contained compression stream is 1.3801 because it must also
  carry the parse segmentation (`CMLZ.md`).
