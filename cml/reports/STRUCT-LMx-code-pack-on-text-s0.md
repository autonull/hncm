# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 90,000,000 B / 78,332,553 tokens; test 10,000,000 B / 8,687,632 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 1.7514 | 1.5216 | 398 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def seven fellows by all performers. Since the end of his first studies are children to the restoration of the fresh left. Studies are other nations of the performers of the performer most branches to the United States in the United States that handle his study at this era.

==== Studies ====
Similarly, bel
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 398 s on one GPU.
