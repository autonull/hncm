# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- corpus `code`: train 32,000,000 B / test 756,752 B
- byte-only control, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 1
- train 32,000,000 B / 32,000,000 tokens; test 756,752 B / 756,752 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| bytes | flat+drop0.1+rope | 14,282,496 | 1.1188 | 1.1188 | 397 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def substitution(G, key=None):
    """Substitution graph (in G) that all most submodule (in G) edges.

    The nodes of a module key `nx.substitutions` and `nx.substitutions`,
    and `G` is an edge attribute holder than `n` nodes will be node 
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 397 s on one GPU.
