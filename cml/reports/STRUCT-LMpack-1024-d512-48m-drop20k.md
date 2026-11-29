# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+drop0.1 head, d512 x 10 x 8, seq 256, batch 32, 20000 steps, seed 0
- train 47,999,998 B / 25,152,221 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+drop0.1 | 32,290,816 | 1.9805 | 1.0460 | 1084 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __repr__(self):
        return "%s <{%s}>" % (self.__class__.__name__, self.__class__.__name__, self.__class__.__name__)

    def __repr__(self):
        return "%s(%s)" % (repr(repr(repr(x))), repr(self.__class__.__name__))

# --- site:sympy/integrals/integrals.py ---
"""
This module relates functions for integral manipulation times in pickle
into acceleration of strings. This module does not decide:

-
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 1084 s on one GPU.
