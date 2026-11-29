# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d384 x 8 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 14,774,016 | 2.2010 | 1.1625 | 306 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __gf__(self, other):
        return False

    def sqf_poly(self, other):
        return self.__class__(gf_poly(other))

    def __gt__(self, other):
        return NotImplemented

    @_sympifyit('other', NotImplemented)
    def __hash__(self, other):
        return NotImplemented

    __rmul__ = __hash__

    def __gt__(self, other):
        if not isinstance(other, str):
            return NotImplemented

    def __abs__(self, other):
        return NotImplemented

    def __hash__(self):
        return hash((self.__class__.__name__, self.complex + self.__
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 306 s on one GPU.
