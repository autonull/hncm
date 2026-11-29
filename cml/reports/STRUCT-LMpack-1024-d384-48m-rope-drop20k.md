# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+drop0.1+rope | 14,675,712 | 1.9976 | 1.0550 | 828 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def is_supersed(self, other):
            return True


class SubsetOp(Operator):
    r"""
    Operator.

    This function is not supersed.

    Parameters
    ==========

    other: Operator
    other: Operator

    _radius: Operator
    _radius: Operator

    Returns
    =======

    same : ReferenceFrame
        The subset of the frame.

    Examples
    ========

    >>> from sympy import symbols
    >>> from sympy.physics.optics import Subset
    >>> a = symbols('a', integer=True)
    >>> a = Subset([Subset([Subset([a, b], [S
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 828 s on one GPU.
