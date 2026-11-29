# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- span + byte tokens, flat+drop0.1 head, d64 x 1 x 4, seq 64, batch 4, 5 steps, seed 0
- train 200,000 B / 137,125 tokens; test 50,000 B / 36,946 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1 | 86,720 | 8.9018 | 6.5777 | 0 |

- test digest `e56eba6914a55d03`; round-trip OK

## Sample

```text
def Q��80e:
          
        re8----------F   retur�ion:
              i,
       ^00  .m��           i.i          return[):
         :
              retur
        if �\�c           i         return      reteturnE�    # )
            [,
  }           i:       if           i           i�" retur�
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 0 s on one GPU.
