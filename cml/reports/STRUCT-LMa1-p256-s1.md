# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 1
- train 32,000,000 B / 22,045,048 tokens; test 756,752 B / 528,664 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat | 4,929,536 | 1.8088 | 1.2637 | 174 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __exclude__(cls, d: int, root: int) -> None:
        if not isinstance(d, MAX_NESIFIX, fill_value, root) and root and filter or bool(d, k) == 0:
            raise SystemException("`inspect` fill this need to a complement module.")
    return And.__eq__(cls, d, d, ig, ig)


def _find_list_filter(x, y, a
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 174 s on one GPU.
