# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, factor head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | factor | 5,454,336 | 2.3672 | 1.2502 | 251 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __sential__(self):
        """Determine edge."""
        return True  # Determine edge
        for chi in self.__name__ in self.__supports__:
            raise ON.NotImplementedError
                value = self.context.context.context.context.context.getcontext.typecontext.getparts(self.__name__))
        value = self.context.context
            achi_function = self.context.context.context.context.context.context.context.context.context.context.close()

        super().__init__(closed
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 251 s on one GPU.
