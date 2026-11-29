# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- span + byte tokens, factor head, d64 x 1 x 4, seq 64, batch 4, 5 steps, seed 0
- train 200,000 B / 137,125 tokens; test 50,000 B / 36,946 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | factor | 119,616 | 8.6578 | 6.3974 | 1 |

- test digest `e56eba6914a55d03`; round-trip OK

## Sample

```text
def �          ret          reti   return          ret��
        rei                    reta##############|��lll!����t��o���ã�v{e:
            �v�ؗ�s[�ó�
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 1 s on one GPU.
