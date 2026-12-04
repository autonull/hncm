# Structural LM: pack-token generation

- pack `runs/a02-256-text-32m/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 90,000,000 B / 54,166,542 tokens; test 10,000,000 B / 6,009,641 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 2.4466 | 1.4703 | 402 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def Garbage flourished to the support of boundaries administered by its operations.

This natural work was an activity in the [[Central Asian Empire|Central Asian Empire]]. After his pre-1980s he returned to [[World War II]] on the [[1980s]]. The American Gulf followed into the [[October 2000s]] in [[1983]], and was a new capital following the current [[Protestantism|Protestant]] concert in [[Protestant]], [[Hermeticism]], bec
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 402 s on one GPU.
