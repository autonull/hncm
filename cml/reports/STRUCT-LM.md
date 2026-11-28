# Structural LM: pack-token generation

`cml struct-lm` trains a causal transformer on the **full parsed stream**:
pack spans become tokens, unmatched bytes stay byte tokens. The model
predicts every next token, so it trains and generates end-to-end. A span
token expands deterministically to its bytes, so every sample decodes to
text.

## Configurations

Common: 32 MB train, 756,752 B test, 10,000 steps, batch 32, seq 256,
seed 0, prompt `def `, 240 new tokens.

| variant | vocab | params | train tokens | bytes/token | val bits/token | val bits/byte | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| bytes (control) | 256 | 4,864,000 | 32,002,334 | 1.00 | 1.3273 | 1.3273 | 228 |
| pack-256 + bytes | 512 | 4,929,536 | 22,045,048 | 1.45 | 1.8097 | 1.2643 | 194 |
| **pack-1,024 + bytes** | **1,280** | **5,126,144** | **16,850,810** | **1.90** | **2.3389** | **1.2353** | **447** |

## Samples

`pack-1,024`:

```text
def _auto_missing_key(parents, unique, cols=None, dtype=None):
    """Returns ``parents`` does not use in ``unique``
    See Also
    --------
    flow_auto_missing_key : International, this method to anspt key
    missing the result is the sympy.matrices.sympy makes does the
    flow-dict of parent values is returned.  For more than ``unique``, then unique values of ``dtype``,
    which we alread
```

`bytes` control:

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

Both decode end-to-end; the pack sample keeps longer coherent phrases.

## Read

- **The architecture works end-to-end**: train, sample, expand spans, decode.
  Artifacts: `runs/struct-lm-pack-256/`, `runs/struct-lm-pack-1024/`,
  `runs/struct-lm-bytes/` (`model.pt`, `config.json`, `sample.txt`).
- At equal steps the pack variants are 4.7% / 6.9% below the byte control in
  bits/byte. More spans (1,024) wins on size: 1.2353.
- **Fairness caveat**: the pack stream has fewer tokens per byte, so at equal
  steps it sees 1.45×/1.90× more bytes. The 1,280-way head also costs 2.3×
  wall time. A strict token- or time-matched control is the next measurement;
  do not read the 6.9% as a free win yet.
- The generative model predicts literals itself, so its bits/byte is higher
  than the charged compression path (`literal-lm`, 0.9446 with the frozen
  trunk). These are different modes of the same architecture.
- Next: arithmetic bitstream encode/decode over this trained stream, and the
  token/time-matched control.
