# Structural LM: pack-token generation

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans; vocab 1280
- span + byte tokens, flat head, d256 x 6 x 8, seq 512, batch 32, 5000 steps, seed 0
- train 32,000,000 B / 16,850,810 tokens; test 756,752 B / 399,676 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-1024+bytes | flat | 5,191,680 | 2.4135 | 1.2747 | 158 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _values.__folunFollockDict[name] = "" + " + ".join(line) + " has much is not None}"
    return __follock__


def _scrypts_crypts(nodex_dict) -> list[tuple[str, str, str]]:
    return list(multigraph['_read__')]


def _scrypts_crypts(node_dict):
    """Convert a list of nodes in convertible list to the values in subprocess. This
    ``multigraph['node_dict[
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 158 s on one GPU.
