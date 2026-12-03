# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- corpus `enwik8_10m`: train 9,000,000 B / test 1,000,000 B
- byte-only control, flat head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 9,000,000 B / 9,000,000 tokens; test 1,000,000 B / 1,000,000 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat | 4,864,000 | 1.8557 | 1.8557 | 213 |

- test digest `93abcdcb36cc400e`; round-trip OK

## Sample

```text
def the public of leave leaves from from the [[Indigenous Revenue]].
*[[1982]] - [[Charles Fright Danphar]] kills in [[Anno Danjord]]
*[[1971]] - The Battle of Nilichen economist in the Union movie
*[[1984]] - [[Pope Wras Lee President]] unsort
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 213 s on one GPU.
