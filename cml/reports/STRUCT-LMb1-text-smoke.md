# Structural LM: pack-token generation

- pack `runs/a02-256-text-smoke/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `enwik8_10m`: train 2,000,000 B / test 200,000 B
- span + byte tokens, flat head, d256 x 6 x 8, seq 256, batch 32, 500 steps, seed 0
- train 2,000,000 B / 1,209,232 tokens; test 200,000 B / 122,160 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat | 4,929,536 | 5.3615 | 3.2748 | 15 |

- test digest `fe467a960bce02b6`; round-trip OK

## Sample

```text
def acheplely]] and frost das that the opordeane nothers. Age debeve [[Aproupitial cory that utentacch olo wikes that coneghowe ffical ageturticus), was [[Comed procausnebualsulandiry ecus that [[Sturodith; Standerdive a murefory), the react to gidils ses, the restrac]] and [[mowible, acaltimive the getiplenameds]] ace of eforlleny of provisting the suberiaial ffor [[evishere pexonfssitrolly al
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 15 s on one GPU.
