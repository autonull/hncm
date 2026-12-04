# Structural LM: pack-token generation

- pack `runs/a02-256-text/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 30500 steps, seed 0
- train 90,000,000 B / 53,738,999 tokens; test 10,000,000 B / 5,935,169 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 2.1602 | 1.2821 | 2021 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def Dirac]], [[Peter Shelley]], and [[Offender (short store)|Offender Christmas]], who had published his first large volume, ''[[Firefox (book)|Fire fox]]'', contains a [[Francisco Franco|franco]] character, and the volumes of April and [[Francis Dirac]], who had been associated with Christmas during his time spent since years but was founded on [[March 23]], [[1905]].

===Later decades===
{
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 2021 s on one GPU.
