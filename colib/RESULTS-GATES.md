# Gate results: generation and pack swap are negative

Status: 2026-11-29. Two one-hour gates after the code bpb result. Both
fail. They narrow the claim; they do not touch the code bpb win.

## Gate 1: generation

Protocol: prompts `import os\n`, `def f(x):\n    `, `class A:\n    `;
5.2M seed 1 and 20M pointer; temperature 0.5/0.8/1.0/1.2; top-k 0/50;
512 B, 2,048 B, and 4,096 B samples.

| model | temps | top-k | lengths | parse |
|---|---|---|---:|---:|
| 5.2M seed 1 | 0.5, 0.8, 1.0, 1.2 | 0, 50 | 512 | 0/12 |
| 5.2M seed 1 | 0.8, 1.0 | 0 | 2,048; 4,096 | 0/4 |
| 20M | 0.5, 0.8, 1.0, 1.2 | 0, 50 | 512 | 0/12 |
| 20M | 0.8, 1.0 | 0 | 2,048; 4,096 | 0/4 |

- Tag coverage is **1.000** in every sample.
- Exact-copy fraction is **0.24–0.56**.
- The samples are plausible code fragments, then degenerate. Example
  (`import os\n`, 5.2M, T=0.8): valid imports and a class header, then an
  unterminated triple-quoted docstring filled with copied garbage
  characters.
- **No sample parses as Python.**

After fixing the uniform window reset (sliding context):

| model | samples | parse |
|---|---|---:|
| 5.2M seq 256 | 48 × 1 KB | **1/48** |
| 5.2M q512 | 16 × 1 KB | **2/16** |
| 5.2M q512, 4 KB trimmed | 4 | **2/4** |

The fix takes generation from 0 to a small positive; it is a real
defect, not a sampling tweak. Full-sample syntax still fails.

Parser-guarded decode (scan back to the longest line prefix that
`ast.parse` accepts):

| model | T | valid prefixes | prefix bytes |
|---|---|---:|---|
| q512 seed 0 | 0.8 | **4/4** | 10–537 |
| q512 seed 1 | 0.8 | **4/4** | 65–183 |
| q512 seed 0 | 1.0 | 3/4 | 111–1103 |
| q512 seed 1 | 1.0 | 2/4 | 38–52 |

At T=0.8 the guarded decoder returns a valid Python prefix for every
prompt, on both seeds. The prefixes are short (10–537 B). This is a
real constrained-generation capability: **valid by construction**, with
prefix length as the metric. It is not a full-program generator.

Conclusion: arity-0 free sampling is not a robust valid-code generator,
but a parser-guarded decode is. The next lever is typed holes (E1) to
make the valid prefix longer and compositional, not more temperature
sweeps.

## Defects found

1. **Uniform window reset:** `continuation` reset the cache every 256
   events and sampled the next event from a uniform prior. A 4 KB
   sample had ~9 random injections. Fixed with a sliding context; parse
   went from 0 to 2/16.
2. **Frame header overhead:** the pointer frame stored 6 bytes per
   window. A compact header (one shared last-chunk length, one 2-byte
   segment length per window) moves q512 from 1.622 to **1.586** and
   passes the strong −0.10 gate.
3. **Chunk-length overflow:** the old 1-byte chunk length cannot encode
   `seq > 256`. The compact format fixes it; q512 round-trips exact.

## Gate 2: zero-shot pack swap

Protocol: repo `.py` split, every 5th file held out (19 train files /
755,086 B, 5 held-out / 97,295 B). Frozen 5.2M pointer. Two 512-unit
packs, same held-out bytes:

| pack | fit on | charged bpb | frame bpb | exact copy | round-trip |
|---|---|---:|---:|---:|---|
| code pack | code corpus train | **2.069** | 1.621 | 0.597 | exact |
| repo pack | repo train | **3.513** | 3.025 | 0.562 | exact |

The repo-fit pack is **1.44 bpb worse** on the same bytes, even though
it was fit on the same repo. Both round-trip exactly.

Conclusion: **zero-shot pack install fails.** The content encoder
transfers, but the pointer head is trained on the code pack's units and
cannot score a new 512-unit pack. The `e_c = Enc(bytes_c)` idea is
necessary but not sufficient; the selection head is pack-specific.

This falsifies the "install is a forward pass" claim at 5.2M. Pack
adaptation needs one of:

1. a **head-only fit** on the new pack (freeze trunk, train `wq`, `byte`,
   `ln`), or
2. a **pack-agnostic head**, trained with pack dropout so new packs are
   in-distribution.

## What still stands

- Parameter-matched code result: 1.652 mean charged bpb (two seeds) vs
  1.694 for the byte trunk, 1.73x fewer decisions, exact 0.617 copy.
- 100% provenance tags in generation samples.
- Exact codec round-trip under both packs.

## Pack adaptation follow-up

The zero-shot failure is not the end. Three fits, same repo holdout:

| arm | repo charged bpb | code charged bpb | note |
|---|---:|---:|---|
| seq-256 code model, code pack | 2.069 | 1.639 | baseline |
| q512 code model, code pack | 1.997 | **1.586** | q512 baseline |
| q512 code-only, repo pack | 3.513 | — | zero-shot install fails |
| head-only fit on repo pack, 5k | 2.407 | — | still loses |
| head-only multi-pack, 2k | 2.554 | 1.685 | no recovery |
| multi-pack from scratch, 4k | 1.954 | 1.855 | trades code |
| **q512 75:25 replay, 1k** | **1.887** | **1.589** | **passes: +0.003 code, −0.110 repo** |
| q512 75:25 LoRA r8, 1k | 2.264 | 1.573 | 89 s; target worse by 0.267 |
| q512 80:20 replay, 2k | 1.875 | 1.617 | repo better, code +0.031 |
| q512 75:25 replay, 2k | 1.851 | 1.617 | repo best, code +0.031 |

- A **1k-step 75:25 source-replay fit** keeps code at 1.589 (within
  0.003 of the 1.586 base) and improves repo from 1.997 to **1.887**.
  Both exact. This passes the adaptation target.
- A 2k fit buys another 0.036 on repo but costs 0.031 on code. The 1k
  checkpoint is the Pareto point.
- Zero-shot install still fails. Adaptation is a **~1.5-minute
  pack-aware fit**, not a forward pass.
- **G5 passes on target bits:** the pack fit moves repo to 1.887,
  while LoRA r8 moves it to 2.264 at the same ~90 s. LoRA improves
  code slightly (1.573) but does not adapt the target.
- Caveat: one seed, untuned LoRA rank/lr. A tuned LoRA could close
  part of the gap; the direction is clear at this scale.

Source-replay passes at 75:25 / 1k. The remaining G5 clause is the
**LoRA baseline**: compare bits-to-adapt and wall-clock, not just
charged bpb.

## Next gates

1. **Typed holes / longer guarded generation:** arity-0 free sampling
   is 2/32; the guarded prefix is 4/4 but short (10–537 B). Holes (E1)
   are the next lever.
2. **Pack-agnostic head:** train with random pack dropout; test a true
   zero-shot install. If it holds, "install is a forward pass" survives
   in a stronger form.
3. **Scale/text:** a 20M q512 run and a text control; the current claim
   is code-only.

Implementation note: the repo pack needs `half=False` in
`PointerCodec`; half precision overflowed in `_encode_group`
(`bad range: 0:INT64_MIN/0`). The float32 path round-trips exact.

The code bpb result and the source-replay adapter are positive. The
generating LM and the zero-shot install are not proven.
