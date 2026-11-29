# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d512 x 10 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 32,290,816 | 2.1033 | 1.1109 | 519 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __new__(cls, *args, **kwargs):
        options = _unpack_construct_dim(*args, **kwargs)
        return options.const(options, **kwargs)

    def constant_boundary(self, *args):
        return self._new_tensor(*args, **kwargs)

    def _eval_inverse(self):
        return _unpack_construct_dim(*args, **kwargs)

    def _eval_power_atan(expr, *expts):
        return _power_atan(expr, **kwargs)


class Pow(RepMatrixExpr):
    """ Exact derivative of the co
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 519 s on one GPU.
