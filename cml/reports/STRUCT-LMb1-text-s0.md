# Structural LM: pack-token generation

- pack `runs/a02-256-text/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 90,000,000 B / 53,738,999 tokens; test 10,000,000 B / 5,935,169 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 2.4822 | 1.4732 | 405 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def Gold with Playing.  His most valuable, Playing's Gold With Boy Warner was first to meet the Baby Gold Warner for Bradford - Oxford Uprising Park, which was first self-received in 1983.  

The Baby Gold Warner was also first effectively than the 1980s first elected instrumental and presumably sent not to be carried out of five many years later.  Playing with the 1980s were observed in 1998, the 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 405 s on one GPU.
