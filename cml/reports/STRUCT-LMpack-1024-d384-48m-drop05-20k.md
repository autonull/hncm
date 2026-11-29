# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+drop0.05 head, d384 x 8 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+drop0.05 | 14,774,016 | 2.0539 | 1.0847 | 704 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def integrate(P, Q, method='taylor'):
    """Convert an Polynomials in Q(t) where polynomials in P(t) is the constext

    Parameters
    ==========

    P :
        - Subtracting of Q.extended Linear and Q.extended_nonnegative of Q.
        - More genonalling constexpr computations in P, K
        - SubtractingObject - P.
    """
    if expr.has(Poly) and len(polys.complexfloating) > 2:
        return Poly(expr.real, self)
    else:
        return Poly(expr, complex_
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 704 s on one GPU.
