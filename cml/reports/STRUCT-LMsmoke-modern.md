# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- span + byte tokens, flat+modern head, d64 x 1 x 4, seq 64, batch 4, 5 steps, seed 0
- train 200,000 B / 137,125 tokens; test 50,000 B / 36,946 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+modern | 85,696 | 8.9169 | 6.5888 | 1 |

- test digest `e56eba6914a55d03`; round-trip OK

## Sample

```text
def �r�):
        >>> {�J:
  ) retur[       sG          retu)
           retu�er)
 
            
        retu
        retueFGk retur�k          retu[    ret�\          if e:
          

           s    ri)
 

   self�     if        retu        re
        if          if X8    #     # 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 1 s on one GPU.
