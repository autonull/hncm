# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat+modern head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+modern | 5,102,848 | 2.3644 | 1.2487 | 242 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def __init__(self, f):
        return self.__init__(f)

    def __getitem__(self):
        return f

    def __lsuccess__(self, f):
        return f"{f[f}]"

    def __repr__(self):
        return f"{f} | {f['floor']}"

    def __next__(self):
        return f.__getitem__()

    def __getitem__(self):
        return f[0]

    def __hash__():
        return f.__hash__()

    def __eq__(self, f):
        return f.__hash__()
        elif isinstance(f, Float):
            r = f.__hash__()
            and r is not the hash_footer is not a hash

    def scatters(self):
        # wake comparisons are 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 242 s on one GPU.
