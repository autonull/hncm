# Structural LM: pack-token generation

- pack `runs/a02-1024-text/artifacts/pack.bin`: 1,024 spans; vocab 1280
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 1
- train 90,000,000 B / 44,901,854 tokens; test 10,000,000 B / 4,967,871 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat+drop0.1+rope | 14,675,712 | 2.9272 | 1.4542 | 410 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def and political and increasingly evidence all itself by the first to discharge the position of the default's life, to gain the [[DNA]]. These international structures have had a successful international dual power of the default experiment, compared with the control of various [[symphony]] to investigate his favorite account of the default.

==Historics==
* Anti-Parliament of the [[United States Constitution of 1549]]: a new position of Howard Mercury works containing [[Hebrew language|Hebrew]] featur
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 410 s on one GPU.
