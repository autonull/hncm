# Concept policy: exact decisions per byte

- repo `/home/me/hncm/cml`; train 19 files/734,132 B, held-out 5 files/77,268 B (every 5th)
- memory 734,132 B; templates `3` min count, runs 2-6; copy min 8 B, cap 64 B
- policy: a template id is one decision; a fill is one lexicon decision, one memory pointer, or one decision per literal byte

| item | bytes/byte |
|---|---:|
| fixed template bytes | 0.342 |
| lexicon fill bytes | 0.283 |
| memory fill bytes | 0.030 |
| literal fill bytes | 0.345 |
| **layout coverage** | **1.000** |
| decisions/B | 0.380 |
| **bytes/decision** | **2.63** |
| round-trip | OK |

## Read

- this is the complete concept policy with zero training: fixed syntax, the fill lexicon, the exact memory, and the byte fallback.
- layout coverage is 1.000 by construction; the literal path is the lossless byte fallback, and its model exactness is the trunk's.
- the memory resolves 0.030 of test bytes with one pointer decision each; the lexicon adds 0.283; literals cost 0.345.
- the sequential budget is 0.380 decisions/B (2.63 B/decision), versus the flat copy's ~1.5x bytes/step.
- training is the next step: SFT the event policy on the exact parse, then DPO on hard preference pairs (both candidates exact).

Took 1.1 s CPU.
