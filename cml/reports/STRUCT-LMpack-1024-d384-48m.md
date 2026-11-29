# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d384 x 8 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 14,774,016 | 2.1790 | 1.1508 | 295 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __refine__(obj: object) -> object:
        obj = finfo(obj)
        return finfo(obj)

    def __lt__(self) -> object:
        return __lt__(self)

    def __reduce__(self) -> Iterator[tuple[str, tuple[str, ...]]]:
        return __reduce__(self)

    def __reduce__(self) -> Iterator[str]:
        if not kwargs:
            raise NotImplementedError(
                "Can only generated into a subclass/optimized_hinge_tuple object.\n"
                "compilation hand
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 295 s on one GPU.
