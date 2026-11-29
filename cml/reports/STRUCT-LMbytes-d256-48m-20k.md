# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- byte-only control, flat head, d256 x 6 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 47,999,998 B / 47,999,998 tokens; test 756,752 B / 756,752 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat | 4,864,000 | 1.2619 | 1.2619 | 339 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _inner_ops(self, name: str, root_dir: str) -> str | None:
        raise NotImplementedError(f"%s path {self._spec_last()} in {root_dir}")

    @property
    def finish_property(self) -> str:
        """This module returned in the property a
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 339 s on one GPU.
