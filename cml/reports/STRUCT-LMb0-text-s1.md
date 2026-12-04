# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- byte-only control, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 1
- train 90,000,000 B / 90,000,000 tokens; test 10,000,000 B / 10,000,000 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat+drop0.1+rope | 14,282,496 | 1.5595 | 1.5595 | 397 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def suspended in the war of the [[Nazi Raymond Roman Empire]], where the most seven years of the [[Gibraltar]] and [[Europe]] is the practice of [[Alliance]] in [[1573]]. The party is central as a [[Alliance of Alliance]]. As [[The Matamintha]]
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 397 s on one GPU.
