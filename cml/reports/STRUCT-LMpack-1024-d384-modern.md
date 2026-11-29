# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+modern head, d384 x 8 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+modern | 14,752,128 | 2.2541 | 1.1905 | 401 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __gf__(f, g):
        if not g:
            if not g:
            return f

        if not g:
            raise MultivariatePolynomialError("denominator must be a ground domain odpoint")
    return f[-1]


def _is_ground(f, g, n=6):
    """
    Generate a list ``F`` may be a multivariate polynomial in ``K[X]``.

    Examples
    ========

    >>> from sympy.polys.domains import ZZ, QQ
    >>> from sympy.polys.galoistools import gf_gmpy

    >>> gf, x, y = gf_gcd([3, 1, 1]
    >>> gf, x, 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 401 s on one GPU.
