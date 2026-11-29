# CMLZ: the arithmetic bitstream

`cml codec encode` writes a `.cmlz` container; `cml codec decode` reads it
back and verifies the input digest.  Both modes use the 32-bit WNC coder in
`codec.py`.  The header carries the model path and hash, the pack identity,
the original length, and the SHA-256 digest.  `--embed-model` and
`--embed-pack` make the artifact independent of the installation.

The payload is the arithmetic stream.  The header is JSON inside a length
prefix, so a file moved without its model needs the embed flags.

## Commands

```bash
# struct: the generative pack LM predicts spans and bytes
uv run cml codec encode \
  --model runs/struct-lm-pack-1024-d512-48m-rope-drop20k/model.pt \
  --in slice --out slice.cmlz
uv run cml codec decode --in slice.cmlz --out slice

# events: the compression event LM plus the frozen byte trunk
uv run cml codec encode \
  --model runs/struct-arch-p256/model.pt \
  --byte-model runs/codec-byte-model-code-756752-d448-l8-q2048/model.pt \
  --in slice --out slice.cmlz
uv run cml codec decode --in slice.cmlz --out slice
```

## Encoder structure

| mode | span channel | byte channel | parse channel |
|---|---|---|---|
| struct | model softmax, every token | same flat softmax | none; the model predicts the token sequence |
| events | event model, span targets only | frozen `-q2048` trunk | adaptive gap lengths |

Struct encode/decode steps one target at a time with the exact prefix the
decoder sees.  A batched window forward is not bit-exact against a growing
prefix: the float kernels differ and arithmetic decoding desynchronizes.

Events encode transmits the greedy parse as a sequence of literal-run
lengths.  Each span is `gap, literal bytes, span id`; the decoder reads the
gap, decodes the literals with the frozen trunk, then decodes the span id
with the literal bytes in context.  Trailing literals are implied by the
original length.

## Measured (64 KiB prefix of the 756,752 B test)

| mode | payload B | payload bpb | header B | stream bpb | round-trip |
|---|---:|---:|---:|---:|---|
| struct | 10,008 | **1.2217** | 574 | 1.2917 | OK |
| events | 12,531 | **1.5297** | 710 | 1.6163 | OK |

- Struct model code length on the same slice: 1.2157 bits/B.  The stream is
  +0.006 bpb above the model, from `quant` rounding and the arithmetic tail.
- Full test struct code length: **1.0411 bits/B** (399,676 tokens).  The
  same +0.006 puts the payload near **1.047**; the 574 B header is +0.006,
  so the stream is **~1.053 bpb**.  The 1,024-span pack is 11,333 B =
  **0.1198 bpb** if charged to one file.
- Events components on the full test: event 0.1290 + literal 0.7850 +
  **gap 0.4355** = 1.3495; pack table 0.0306; charged **1.3801 bpb**.
  The 64 KiB measurement (1.5297) is higher because that slice's literals
  cost 0.9465 bpb, not 0.7850.

## The parse channel was uncharged

The compression report's 0.9446 is `event + literal + table`.  It assumes
the decoder already knows where every span starts.  A self-contained stream
must carry that segmentation, and the adaptive gap model costs **0.4355
bpb** on the 256-span pack.

| spans | gap bpb | event | literal | table | charged |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.2077 | 0.0397 | 0.9119 | 0.0159 | 1.1752 |
| **256** | **0.4355** | **0.1290** | **0.7850** | **0.0306** | **1.3801** |
| 512 | 0.5327 | 0.2928 | 0.6420 | 0.0585 | 1.5260 |
| 1,024 | 0.5121 | 0.4573 | 0.5227 | 0.1198 | 1.6119 |

The parse cost grows faster than the table saves.  With the parse charged,
the smallest pack wins, and even 128 spans (**1.1752**) loses to the frozen
trunk (**0.974**) and to the generative bitstream (**~1.053**).

## Read

- **The bitstream round-trips both modes with a digest.**  The struct stream
  matches the model's own code length to 0.006 bpb.
- **The compression mode is not a codec yet.**  Its 0.9446 is a lower bound
  that omits the parse channel.  The real charged stream is 1.3801 at 256
  spans and 1.1752 at 128 spans.
- **The generative mode is the only real structural bitstream below the
  pack table.**  Its 1.0411 + 0.006 tail is the honest number; charge the
  1,024-span pack and it is ~1.17.
- A parse model would need to code the segmentation in under 0.06 bpb to
  recover the 1.004 target.  The measured order-0 gap entropy is 4.0
  bits/span = 0.435 bpb; order-1 and span-conditioned models stay near 3.3
  bits/span.  Treat the compression claim as closed until a model beats
  that by an order of magnitude.
