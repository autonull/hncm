# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d640 x 12 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 60,035,840 | 2.0937 | 1.1058 | 1010 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __getitem__(cls, index: int) -> bool:
        return cls.__getitem__(cls, index)

    @property
    def to_dict(self) -> dict[int, str]:
        return dict(self.__getitem__(cls))

    @classmethod
    def _from_dict(cls, index: int | str) -> Dict:
        """
        If the index is dict, this will create a dictionary integral roots
        of the same index as the dictionary.

        Only a subclass of the toplevel should not be inserted.
        """
        index = _get_to
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 1010 s on one GPU.
