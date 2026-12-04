# Structural LM: pack-token generation

- pack `runs/a02-256-text-32m/artifacts/pack.bin`: 256 spans; vocab 512
- corpus `code`: train 32,000,000 B / test 756,752 B
- span + byte tokens, flat+drop0.1+rope head, d384 x 8 x 8, seq 512, batch 32, 6000 steps, seed 0
- train 32,000,000 B / 19,950,753 tokens; test 756,752 B / 445,739 tokens

| variant | head | params | val bits/token | val bits/byte | seconds |
|---|---|---:|---:|---:|---:|
| pack-256+bytes | flat+drop0.1+rope | 14,380,800 | 1.7982 | 1.0592 | 398 |

- test digest `05dc8225931ea33b`; round-trip OK

## Sample

```text
def _set_words(self) -> None:
        # Relative path with nodes in the set-path, depends on it.
        if self._path_path is None:
            raise nx.NetworkXError(f"node {self._node} not in self._path_path:")
        self._set_words(f"node_info["path"])
        self._cache = {self._node_info} not in self._succ[path]
        self._set_words(f"node_info, {self._
```

## Read

- The model predicts every next token over the parsed stream; span
  tokens expand to their bytes, so generation decodes end-to-end.
- The factorized head predicts span-vs-byte first, then the symbol,
  so the structural decision is explicit.
- val bits/byte is the code length of the test under this variant;
  it is not the charged compression metric (that is `literal-lm`).

Took 398 s on one GPU.
