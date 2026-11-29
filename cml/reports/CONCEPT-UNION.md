# Concept memory: exact templates vs the flat copy

- repo `/home/me/hncm/cml`; train 19 files/727,593 B, held-out 5 files/77,268 B (every 5th)
- templates: token runs 2-6, min count 3, at least 6 fixed bytes, fewer holes than tokens
- flat copy: greedy longest match from train, min 8 B, cap 64 B, 2048 B window

| channel | coverage |
|---|---:|
| template hits (fixed + fills) | 0.713 |
| unseen fill combinations | 0.445 |
| flat copy | 0.877 |
| **union** | **0.954** |
| template only | 0.077 |
| flat only | 0.242 |
| neither | 0.046 |
| round-trip | OK |

## Read

- the concept channel adds +0.077 exact coverage over the flat copy; it is complementary, not a replacement.
- 0.445 of held-out bytes are known templates with new fills: composition, not memorized lookup.
- the pack is the arity-0 fragment; the template library is the arity-n fragment; both realize exact bytes.
- this is representation, not reasoning: the next gate is a held-out (template, slot, fill) choice with a learned event model (`TEMPLATES.md` T1).

Took 1.7 s CPU.
