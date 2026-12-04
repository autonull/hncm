# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `code`: train 32,000,000 B / test 756,752 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 32,000,000 B / 22,045,048 tokens; test 756,752 B / 528,664 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 1.5227 | 1.0637 | 398 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _eval_expand_func(self, expr):
        # Save a lookup of function can be used to create the expansion
        # function is saved for function/particular expansion; create the particular
        # function.
        if self.is_commutative is False or self.is_commutative:
            from sympy.functions.elementary.exponential import expand_fun
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 398 s on one GPU.
