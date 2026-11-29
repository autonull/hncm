# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d384 x 8 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 14,774,016 | 2.3389 | 1.2353 | 600 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __init__(self, commutator, fiber_commutator):
        """Compose the commutator to get the class of ``commutator``.

        Explanation
        ===========

        The commutator to be used to the commutator to get the commutator to the
        intermediate which might might contain integers. The class is that class
        that a preprocessing indicated by ``add`` is set. The default is
        not preprocessing indicated by the class idd preprocessor instead.

        
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 600 s on one GPU.
