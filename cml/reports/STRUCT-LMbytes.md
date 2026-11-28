# Structural LM: pack-token generation

- pack `runs/a02-256/artifacts/pack.bin`: 256 spans; vocab 256
- byte-only control, d256 x 6 x 8, seq 256, batch 32, 10000 steps, seed 0
- train 32,000,000 B / 32,000,000 tokens; test 756,752 B / 756,752 tokens

| variant | params | val bits/token | val bits/byte | seconds |
|---|---:|---:|---:|---:|
| bytes | 4,864,000 | 1.3273 | 1.3273 | 228 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _init_degree_index(G):
    """Inf graph type to degree.

    The graph containing for node in G.

    Parameters
    ----------
    G : NetworkX Graph

    Notice and a node method degree in the graph.

    This is a multigraph as a determi
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).
- Compare the pack variant against the byte-only control at the same
  params, data, and steps. One variable: the vocabulary.

Took 228 s on one GPU.
