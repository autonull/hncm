# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- installed from `runs/struct-lm-a0-byte-s1`: span rows seeded from bytes
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 5000 steps, seed 1
- train 32,000,000 B / 22,045,048 tokens; test 756,752 B / 528,664 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat | 4,929,536 | 1.7799 | 1.2434 | 83 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _stringified_context(self, context):
        if context.islower(context.base):
            yield context.context(), Keyword.Type
        else:
            context.test, testing.keyword_from(
                context.parse_context(), testing.keyword_context()
            )
            yield context.stack.stack.stack_context(), 'DO context's context's used
                na
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 83 s on one GPU.
