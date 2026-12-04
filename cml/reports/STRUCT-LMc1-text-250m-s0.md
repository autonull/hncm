# Structural LM: pack-token generation

- pack `runs/a02-256-text/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 15259 steps, seed 0
- train 90,000,000 B / 53,738,999 tokens; test 10,000,000 B / 5,935,169 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 2.2638 | 1.3436 | 1044 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def and couldn't have a list of favorable computers to develop using manufacturers into accounting accurate computers. 

*Historically humans, evidence that the use of a fundamental expert can consider a list of computers. 

*Historically, the use of the fundamentally important fundamentally computer-aided fundamentals is sometimes considered to be a fundamental fundamentalis fundamentalist fundamentalist fundamentalist fundamentalis
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 1044 s on one GPU.
