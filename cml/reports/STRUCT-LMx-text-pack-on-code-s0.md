# Structural LM: pack-token generation

- pack `runs/a02-256-text/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `code`: train 32,000,000 B / test 756,752 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 32,000,000 B / 19,918,429 tokens; test 756,752 B / 445,326 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 1.7757 | 1.0450 | 406 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _is_series(self):
        return self.dom, self.dom, self.dom, self.dom, self.dom, self.dom, self.dom, self.dom, self.dom, self.dom)

    def __radd__(self, other):
        return self * (other.dom, self.dom)

    def __rfloordiv__(self, other):
        return self.dom, self.dom, self.dom, self.dom

    def __rfloordiv__(self, *gens, **args):
        return self
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 406 s on one GPU.
