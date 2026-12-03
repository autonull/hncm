# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- installed from `runs/struct-lm-a0-byte-s0`: span rows seeded from bytes
- selector fit: trunk frozen; embedding/head trains
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 1000 steps, seed 0
- train 32,000,000 B / 22,045,048 tokens; test 756,752 B / 528,664 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat | 4,929,536 | 2.3759 | 1.6598 | 16 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def array(self) -> None:
     if self.... dtionname == 'SYMPY':
            is_dimensionnatly = True
    else:
 if sympy.plotting.remon import SYMPY_MACLOSE_VAL
        else:
            set_fixed(array)

    # Fixed format indications
        # Implicat indication maclose plotting by finnede format.
    ins_corm, array = arr.complex_fixed(
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 16 s on one GPU.
