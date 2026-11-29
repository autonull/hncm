# Exact lines: the second structural channel

The compression path and the exact-line capability are different channels.
This report measures the exact-line channel on the same 756,752 B test, with
its own table charged.

## Definition

A line is **fully exact** when every byte is reconstructible from a template's
fixed bytes and fills that are copied locally or from the train pack; no
literal byte is spent on the line. Templates are induced on 8 MB train
(`min_fill=8, min_count=3, max_n=6`), sorted by frequency, top K kept.

## Template channel alone

| K | exact lines | coverage | table | table bpb | flat codec total |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.099 | 0.121 | 5,564 B | 0.059 | 1.010 |
| **512** | **0.155** | **0.163** | **11,950 B** | **0.126** | **1.026** |
| 1,024 | 0.188 | 0.185 | 25,104 B | 0.265 | 1.035 |

The flat codec uses `log2(K)` per template id and 11/21 bits per local/pack
fill pointer. It is a capability codec, not a compression win: its literal
share is 0.837, so the trunk still codes most bytes.

## Union with the span codec

Remove the 3,345 exact template lines (15.5%) from the test, run the trained
256-span event codec on the remaining 710,801 B, and add the template channel:

| channel | bpb |
|---|---:|
| span codec on the non-exact lines (charged, rescaled) | 0.9480 |
| template ids + fill pointers | 0.1348 |
| template table, 11,950 B | 0.1264 |
| **union total** | **1.2092** |
| exact lines | **0.155** |

## Read

- Exactness is **not free**: at 15.5% exact lines the union costs 1.2092,
  because the template table (0.126) and template decisions (0.135) are added
  while the span codec already covers the rest at 0.948.
- The compression path (256-span pack, event context, frozen trunk) is
  **0.9446 charged with 0.056 exact lines**. The two goals trade.
- Therefore exactness is a **mode**, not a term in the compression objective:
  ship the span codec for size and the template channel when a caller needs
  line-exact recall. Do not merge the tables by default.
- The real bitstream now exists (`CMLZ.md`).  The event stream round-trips
  but costs 1.3801 charged once the parse channel is included; the old
  0.9446 was a lower bound.  The generative stream is ~1.05.
