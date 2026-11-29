# Structural LM: pack-token generation

`cml struct-lm` trains a causal transformer on the **full parsed stream**:
pack spans become tokens, unmatched bytes stay byte tokens. The model
predicts every next token, so it trains and generates end-to-end. A span
token expands deterministically to its bytes, so every sample decodes to
text.

Common: 32 MB or 48 MB train, 756,752 B test, 10,000 steps (unless noted),
batch 32, seq 256, seed 0, prompt `def `, 240 new tokens.

## Variants

| variant | head | params | train tokens | val bits/token | val bits/byte | seconds |
|---|---|---|---:|---:|---:|---:|
| bytes (control) | flat | 4,864,000 | 32.0M | 1.3273 | 1.3273 | 228 |
| pack-256 | flat | 4,929,536 | 22.0M | 1.8097 | 1.2643 | 194 |
| pack-1,024 | flat | 5,126,144 | 16.9M | 2.3389 | 1.2353 | 447 |
| pack-1,024 | factor | 5,454,336 | 16.9M | 2.3672 | 1.2502 | 251 |
| pack-1,024 | modern | 5,102,848 | 16.9M | — | 1.2487 | 242 |
| pack-1,024, seq 512, 5k | flat | 5,191,680 | 16.9M | 2.4135 | 1.2747 | 158 |
| pack-1,024, 48 MB | flat | 5,126,144 | 25.2M | 2.3531 | 1.2428 | 165 |
| pack-1,024, d384 | flat | 14,774,016 | 16.9M | 2.2010 | 1.1625 | 306 |
| pack-1,024, d384 | modern | 14,752,128 | 16.9M | — | 1.1905 | 401 |
| pack-1,024, d384, 20k | flat | 14,774,016 | 16.9M | 2.3389 | 1.2353 | 600 |
| pack-1,024, d384, 48 MB | flat | 14,774,016 | 25.2M | 2.1790 | 1.1508 | 295 |
| **pack-1,024, d512, 48 MB** | flat | **32,290,816** | 25.2M | **2.1033** | **1.1109** | **519** |
| pack-1,024, d640, 48 MB | flat | 60,035,840 | 25.2M | 2.0937 | **1.1058** | 1,010 |

## Scaling curve (48 MB, flat)

| d × layers | params | bits/byte | seconds |
|---|---:|---:|---:|
| 256 × 6 | 5.1M | 1.2428 | 165 |
| 384 × 8 | 14.8M | 1.1508 | 295 |
| 512 × 10 | 32.3M | 1.1109 | 519 |
| 640 × 12 | 60.0M | 1.1058 | 1,010 |

## Samples

`d640 × 12, 48 MB`:

```text
def __getitem__(cls, index: int) -> bool:
        return cls.__getitem__(cls, index)
    @property
    def to_dict(self) -> dict[int, str]:
        return dict(self.__getitem__(cls))
    @classmethod
    def _from_dict(cls, index: int | str) -> Dict:
        """
        If the index is dict, this will create a dictionary integral roots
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

## Read

- **The architecture works end-to-end**: train, sample, expand spans, decode.
  Artifacts: `runs/struct-lm-<tag>/` (`model.pt`, `config.json`,
  `sample.txt`).
- The pack vocabulary beats the byte control at equal steps: 1.2643/1.2353
  vs 1.3273 at 5M params. The pack LM uses 1.45–1.90 B/token.
- **Capacity is the dominant lever**: 5.1M → 32.3M params gives 1.2428 →
  1.1109 (−10.6%) on 48 MB. d640 adds only 0.5% for 2× time; d512 is the
  efficient point.
- More data helps at capacity: d384 32 MB 1.1625 → 48 MB 1.1508.
- More steps overfit at this budget: d384 32 MB 20k → 1.2353 vs 10k 1.1625.
- Factor and modern heads are ~1–2% worse in bits but ~40% faster; keep the
  flat/standard block for quality, and keep them as speed variants.
- Seq 512 at half the updates is worse (1.2747); context and updates are
  confounded.
- Fairness caveat: the pack stream sees 1.45–1.90× more bytes per step than
  the byte control. Run a token/time-matched control before a strict power
  claim. The scaling curve above is the stronger evidence.
- The generative model predicts literals itself, so its bits/byte is higher
  than the charged compression path (`literal-lm`, 0.9446 with the frozen
  trunk). Different modes of the same architecture.
