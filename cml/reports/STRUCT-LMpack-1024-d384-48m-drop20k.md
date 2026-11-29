# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+drop0.1 head, d384 x 8 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+drop0.1 | 14,774,016 | 2.0563 | 1.0860 | 619 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def integrate(expr, **kwargs):
        if isinstance(expr, Expr):
            return expr

        # TODO: Avoid chain.  It creates a few bw_graph with expression
        # centers of the exact integrand by making a limitation sign
        expr, reversed, chain, sign, index = _reversed_expr(expr, **kwargs)
        # ODE: The integrand hint is chained by the provided expr.
        # TODO: add a limitation should always be replaced with
        # the fe
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 619 s on one GPU.
