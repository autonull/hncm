# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `code`: train 32,000,000 B / test 756,752 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 1
- train 32,000,000 B / 22,045,048 tokens; test 756,752 B / 528,664 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 1.5231 | 1.0640 | 399 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __init__(self) -> str:
        return self.__class__.__name__

    def __deprecated__(self) -> list[str]:
        return []

    def __init__(self) -> None:
        self.ximplementation = self.__name__
        self.current_lockpath: str = current_lockpath
        self.strip_force_lockpath = self.__file_within_lockpath(strip_force_lockpath)

        def __call__(self) -> st
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 399 s on one GPU.
