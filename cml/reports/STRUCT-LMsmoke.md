# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- span + byte tokens, d64 x 1 x 4, seq 64, batch 4, 5 steps, seed 0
- train 200,000 B / 137,125 tokens; test 50,000 B / 36,946 tokens

| variant | params | val bits/token | val bits/byte | seconds |
|---|---:|---:|---:|---:|
| pack-256+bytes | 86,720 | 8.8916 | 6.5702 | 0 |

- test digest `e56eba6914a55d03`; round-trip OK

## Sample

```text
def ,
      returff):
       '     reterb       if   retur�           retur[n[----------a):
      returlc�            # eturn �   returk----------:
              i\           r['  eturn  retureturn�,
       self.i�[)
           �           retur�     ret��   retur�):
            ret\9
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).
- Compare the pack variant against the byte-only control at the same
  params, data, and steps. One variable: the vocabulary.

Took 0 s on one GPU.
