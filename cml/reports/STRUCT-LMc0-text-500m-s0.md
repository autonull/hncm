# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- byte-only control, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 30500 steps, seed 0
- train 90,000,000 B / 90,000,000 tokens; test 10,000,000 B / 10,000,000 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat+drop0.1+rope | 14,282,496 | 1.3396 | 1.3396 | 2017 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def the USSR was ordered in [[1999]] by a development caused by the [[International Navigation Service]]. Although this view was primarily the first trend in the USSR, the government has been received in 2002, returned to the UK.

As of [[2005]
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 2017 s on one GPU.
