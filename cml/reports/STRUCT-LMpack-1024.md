# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | params | val bits/token | val bits/byte | seconds |
|---|---:|---:|---:|---:|
| pack-1024+bytes | 5,126,144 | 2.3389 | 1.2353 | 447 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def  values.


def _auto_missing_key(parents, unique, cols=None, dtype=None):
    """Returns ``parents`` does not use in ``unique``

    See Also
    --------
    flow_auto_missing_key : International, this method to anspt key
    missing the result is the sympy.matrices.sympy makes does the
    flow-dict of parent values is returned.  For more than ``unique``, then unique values of ``dtype``,
    which we alread
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).
- Compare the pack variant against the byte-only control at the same
  params, data, and steps. One variable: the vocabulary.

Took 447 s on one GPU.
