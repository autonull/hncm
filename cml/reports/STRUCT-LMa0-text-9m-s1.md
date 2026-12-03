# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- corpus `enwik8_10m`: train 9,000,000 B / test 1,000,000 B
- byte-only control, flat head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 1
- train 9,000,000 B / 9,000,000 tokens; test 1,000,000 B / 1,000,000 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat | 4,864,000 | 1.8594 | 1.8594 | 156 |

- test digest `93abcdcb36cc400e`; round-trip OK

## Sample

```text
def in which it is unsupposedly as the [[Battle of Mars]] on the operation of ''[[Fall of Mars]]''. 

Alabaster is formed on the men &quot;[[Samuel (mars)|Samuel Samuel]]&quot; of Illinois as well as healing assistant the same disappearance of 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 156 s on one GPU.
