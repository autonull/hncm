# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 5,126,144 | 2.3531 | 1.2428 | 165 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __infinal__(self):
        return self.__call__.__name__

    def __hash__(self, a):
        return self.__call__

    def __le__(self):
        return self.__call__.__name__

    def __hash__(self):
        r"""show a hyperbasis(x) and x^2 + x^2 + y^n" by using a list (x, y).

        Use ``AnalyticInterval`` is a list of (x, y) Hyperbolic (default)
        otherwise it is an another infinity.

        Hashable and describes of points
        ``(x, y)``.

        If the initial converge ``(
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 165 s on one GPU.
