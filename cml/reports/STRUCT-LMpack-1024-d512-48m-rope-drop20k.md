# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+drop0.1+rope head, d512 x 10 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+drop0.1+rope | 32,159,744 | 1.9712 | 1.0411 | 1253 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __getattr__(
        self,
        name: str,
        filename: str | None = None,
        formatter: str | None = None,
        attr_name: str | None = None,
    ) -> tuple[str, str | None, str]:
        """Iterate over the attributes of the given file.

        Parameters
        ----------
        name : str or file
            If given, returns the attributes of the given file.

    filename : str
            The filename to use to write the file.

        formatter : str or file, optional
            The formatter for formatting paths. The formatter
            will be collected using the 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 1253 s on one GPU.
