# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- corpus `enwik8_10m`: train 2,000,000 B / test 200,000 B
- byte-only control, flat head, d256 x 6 x 8, seq 256, batch 32, 500 steps, seed 0
- train 2,000,000 B / 2,000,000 tokens; test 200,000 B / 200,000 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat | 4,864,000 | 3.6178 | 3.6178 | 23 |

- test digest `fe467a960bce02b6`; round-trip OK

## Sample

```text
def ofrspuenginon len toled binerinun gro.
A[[[Inloge Neiorane Trgusagatya]]] blian Mof 115 s h [[Ma]] [[Cickiminsoura]] ise ty [[doshieitetesuope]]'''', [[anminitictis 199]]' g [[pleno]]. [[[Sove Statritstecof Son 1998]]]], n inoros ave [[[[An
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 23 s on one GPU.
