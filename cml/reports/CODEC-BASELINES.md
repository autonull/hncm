# The exact codec against stock compressors

Status: 2026-11-30. Same 756,752 B code holdout for every arm. The
exact pointer codec is **not a compression product**: it loses to xz
and zstd and is 250-10,000x slower. Its claim is exact, auditable
span emission, not ratio.

## Numbers

| arm | bytes | ratio | encode | decode |
|---|---:|---:|---:|---:|
| **pointer 512 frame** | **152,156** | **0.2011** | **53.2 s** | **54.9 s** |
| gzip -9 | 158,109 | 0.2089 | 0.07 s | 0.002 s |
| zstd -19 | 132,616 | 0.1752 | 0.22 s | 0.005 s |
| zstd -22 | 132,556 | 0.1752 | 0.28 s | 0.005 s |
| xz -9e | **129,916** | **0.1717** | 0.18 s | 0.005 s |

- The codec's payload is 150,452 B (0.1988); the frame adds 1,704 B
  of header. The `pointer-codec encode` CLI writes the payload; the
  gate report counts the frame.
- **3.8% smaller than gzip -9.** A real but small win.
- **12.9% larger than zstd -19** and **14.6% larger than xz -9e.**
  The general-purpose compressors win on size.
- **250x slower to encode** than zstd -19 (53.2 s vs 0.22 s) and
  **~11,000x slower to decode** (54.9 s vs 0.005 s). It needs a 3080;
  xz and zstd need a CPU core.
- Exact on the full slice for every arm; the codec is also exact, so
  this is a size-and-speed comparison, not a correctness one.

## Verdict

- **P1 is an exact span emitter, not a compressor.** Its defensible
  claim is: every output byte is tagged `copy@offset` or `~neural`, and
  the decoder resolves the index exactly. It cannot claim a ratio win.
- The earlier 5M bpb win is a model result, not a product result: it
  compares to a byte transformer at equal parameters, not to xz.
- Do not ship it as "better compression". Ship it as an auditable
  codec, or do not ship it.
- The only remaining product angle is provenance and span structure:
  a reader can verify which bytes are copied and from where. If that
  audit is not worth 250x encode time, the product has no case on
  this hardware.

## Caveats

- One split, one seed, one machine. Times are wall-clock on the same
  host; the codec uses the GPU, the stock tools use one CPU core.
- xz `-9e` is the strongest preset; zstd `-19` is the usual
  high-ratio setting. Neither is tuned to code.
- The codec's frame includes the pack; xz/zstd have no model and no
  installed data. Weights and pack are reported separately, as before.
- Decode time is the sequential arithmetic decode of the full slice;
  no random access is available, so a small read pays the full pass.

## Reproduce

```bash
cd cml
uv run python -c "import cml; open('/tmp/code-test.bin','wb').write(cml.code_corpus().test)"
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000
uv run cml pointer-codec encode --run concept-pointer-code-a512-s8000 \
  --in /tmp/code-test.bin --out /tmp/code-test.pointer
uv run cml pointer-codec decode --run concept-pointer-code-a512-s8000 \
  --in /tmp/code-test.pointer --out /tmp/code-test.out
gzip -9 -c /tmp/code-test.bin | wc -c
xz -9e -c /tmp/code-test.bin | wc -c
zstd -19 --ultra -c /tmp/code-test.bin | wc -c
```
