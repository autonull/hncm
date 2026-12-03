# Structural LM: pack-token generation

- pack `runs/a02-256-text-9m/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_10m`: train 9,000,000 B / test 1,000,000 B
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 1
- train 9,000,000 B / 5,408,580 tokens; test 1,000,000 B / 607,146 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat | 4,929,536 | 3.0793 | 1.8696 | 183 |

- test digest `93abcdcb36cc400e`; round-trip OK

## Sample

```text
def Bolt]] and [[Stippot]] set in dates in the [[Spanish Canon]] and by [[July 23]], [[1524]], whereas an about 700 miles were performed by [[John Baker]], [[Punic Cavalry]] and [[November 22]], [[1628]], first years only became the presidential league for four China Medicine. It was divided after [[Petroleum]], but Alexander at the [[Suegery]] freedoms were declare to receive the main year 1730-1600 and afterul record a
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 183 s on one GPU.
