# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 22,045,048 tokens; test 756,752 B / 528,664 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat | 4,929,536 | 1.8097 | 1.2643 | 206 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def array(s, n=None):
        """
        Calculate the key with ``value`` objects when any signature ``s`` and ``s[i]``.

        When ``n`` is an array, and will be returned to be an
        attribute array.

        The axis signature is already only will not specified for each signature, and
        ``axis=-1``, since the k
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 206 s on one GPU.
