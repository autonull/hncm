# Structural LM: pack-token generation

- pack `runs/a02-4096-text/artifacts/pack.bin`: 4,096 spans; vocab 4352
- corpus `enwik8_100m`: train 90,000,000 B / test 10,000,000 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 90,000,000 B / 35,799,419 tokens; test 10,000,000 B / 3,956,910 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-4096+bytes | flat+drop0.1+rope | 15,855,360 | 3.6751 | 1.4542 | 493 |

- test digest `10c136c4dc9db600`; round-trip OK

## Sample

```text
def from European countries for [[World War II]].  On [[George W. General International|George W. General International]] [[1996]] to [[World War II]]: [[Richard Wright]] regime has an independence in treaty development. The [[President Royal Management Assembly]] was a popular development of experience in the Australians' socialist key member stations at [[Luxembourg]], [[Portugal Design, Wales Administration]] in the [[Confederate Congress]] (see [[U.S. Confederate Security Council]]). The result as a member of the Australian Company's government has been able to develop their own [[government]]. In [[October 2005]], a colle
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 493 s on one GPU.
