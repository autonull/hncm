# Product ledger: charged tables, real wins

Status: 2026-12-01.  Every row charges its table, its parse channel, and
its baseline.  This is the zero-GPU consolidation (T4) after the neural
branch was frozen by the resource budget (`TODO12.md` §0e).

## North star: copy-or-generate

The product is a **language model with exact memory**, not a compressor.

| memory | held-out | copy coverage | precision | trunk exact | combined | benefit | recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 MB pack | 100 KB | **0.784** | **1.000** | 0.778 | **0.909** | **+0.131** | **0.589** |
| repo memory (version) | 278 KB | **0.993** | **1.000** | 0.819 | **0.997** | **+0.178** | **0.985** |
| repo memory (cross-file) | 278 KB | **0.871** | **1.000** | 0.819 | **0.942** | **+0.123** | **0.681** |
| repo memory (cross-project) | 44-68 KB | **0.835-0.892** | **1.000** | 0.787-0.844 | **0.925-0.957** | +0.113-0.138 | 0.650-0.723 |

The zero-training copy covers 78.4% of held-out bytes exactly and removes
58.9% of the trunk's next-byte errors.  The trunk already gets 83.3% of
the copied bytes right; the gain is the 16.7% it would miss.  A 90 MB repo
memory lifts coverage to **99.3%** when the held-out file's earlier
versions stay in the pack, and **87.1%** when its whole history is removed.
The copy has no cost model, so the remaining model problem is the gate.
See `COPY-ACCURACY.md`, `COPY-REPO.md`, and `TODO12.md` §0g.

## Concept memory: arity n

The pack is the **arity-0** concept memory.  A concept in `hncm.r4/r6/r7`
is an exact template with typed holes; `templates.py`/`tpack.py` are the
**arity-n** fragment.  On a 19/5 file holdout of this repo:

| channel | coverage |
|---|---:|
| template hits (fixed + fills) | 0.713 |
| unseen fill combinations | 0.445 |
| flat copy | 0.877 |
| **union** | **0.954** |
| template only | **+0.077** |

The concept channel is complementary, not a replacement.  44.5% of
held-out bytes are known templates with new fills: composition, not
memorized lookup.  This is representation, not reasoning; the reasoning
gate is a held-out `(template, slot, fill)` choice with a learned event
model.  See `CONCEPT-UNION.md`, `TEMPLATES.md`, and `COMPOSITION.md`.

The complete zero-training policy is **0.380 decisions/B (2.63
B/decision)**: fixed 0.342, lexicon fills 0.283, memory fills 0.030,
literals 0.345; layout coverage 1.000 by construction.  The literal fills
are the SFT target; the memory pointer is small at this scale.  SFT the
event policy on the exact parse, then DPO on hard pairs where both
candidates are exact.  See `CONCEPT-POLICY.md`.

The exact product is `cml concept-codec`: fit a template pack on a repo,
then encode/decode any file with templates + fills + memory + literals.
A 30 KB held-out file: **0.690 B/B frame, 21.31 B/decision, exact**, with the
125 KB table charged once.  The frame carries the length, the SHA-256,
and the pack SHA; a tampered or mis-installed frame is refused.  The
table dominates small files; the product is exact structure, not a ratio
win.  See `CONCEPT-CODEC.md`.

SFT reaches 0.117-0.129 fill accuracy and 4-6% on new combinations.
DPO does not create the capability: aggressive DPO collapses to
0.058 / 0.9%, conservative DPO ties 0.117 / 4.2%.  The copy-pointer
ceiling is **0.751**: 75.1% of held-out fills appear earlier in the
context, but a trivial recent-same-kind pointer gets 0.099 and SFT gets
0.127.  Selection, not vocabulary, is the gap; a learned pointer over
the context is the next lever.  See `EVENT-LM.md`.

## Real wins

| product | table charged | size | baseline | exact |
|---|---|---:|---:|---|
| repo memory | first version | **40.0x** | gzip 6.1x | yes |
| repo delta | none | **8.3x** | — | yes |
| frozen trunk `-q2048` | none | **0.974 bpb** | 1.265 byte control | no |
| fast pack + 4.86M trunk | 11,333 B | **0.804 bpb**, 3.19x faster | 1.265 trunk | no |
| copy-lm | pack | **1.56x** bytes/step | — | 100% |
| **CMLP portfolio** | model installed | **min(struct, gzip) + 10 B** | gzip | digest / zlib |

The repo memory and delta are the only large, exact wins.  The trunk is
the best ratio.  The fast pack is a **speed** mode: 0.804 beats the 4.86M
control 1.265, but loses to the 78 MB trunk 0.974.  CMLP is the general
product: code -> struct, off-domain -> gzip, chosen by actual size.

### Trunk domain (16 KiB, 2,048-byte chunks)

| corpus | bpb |
|---|---:|
| code | **1.238** |
| shakespeare | 3.224 |
| json | 2.835 |
| toml | 2.809 |
| log | 2.536 |

The trunk is a **code** model.  Do not quote 0.974 as a general codec.
Chunk 2,048 is best; 1,024 costs +0.06, 512 +0.16, 256 +0.30.  There is
no cheap random-access win.

### Struct vs gzip

| code slice | struct stream | gzip | winner |
|---:|---:|---:|---|
| 4 KiB | **1,109 B / 2.166 bpb** | 1,508 / 2.945 | struct |
| 16 KiB | **3,275 B / 1.599 bpb** | 4,582 / 2.237 | struct |

CMLP stores the smaller and adds 10 B.  On 4 KiB prose it stores gzip
(1,967 B / 3.842 bpb).  The struct arm is exact; see `CMLP.md`.

Struct speed-size on 4 KiB code: pack 256 **1,187 B / 2.318 bpb / 8.0 s /
4.9M**; pack 1,024 **1,099 B / 2.146 bpb / 13.0 s / 32.2M**.  The
1,024 arm is 8% smaller and 1.6x slower; the 256 arm is the fast mode.

### Template break-even

The largest local code corpus is the 90 MB version history in
`REPO-MEMORY.md`.  The 844 KB template table is 0.075 bpb there; the net
gain is 0.038 bpb, so it still loses by 0.037.  No local corpus crosses
the 178 MB break-even.  Keep the template channel exact-only, not a
compression product.

## Exactness / research, not ratio

| product | table charged | charged size | note |
|---|---|---:|---|
| struct bitstream | 11,333 B | **1.17 bpb** | 1.047 payload; exact digest |
| event bitstream | 2,895 B | **1.3801 bpb** | parse charged |
| exact lines | 11,950 B | **1.2092 bpb** | 15.5% exact |
| template install | 844 KB | 1.116 on 79.5 KB; **break-even 178 MB** | table uncharged in `TPACK-SCORE.md` |
| pack probe | 11,333 B | **1.316** with parse | 0.804 with free ids |

The template pack's net gain is 0.038 bpb before its table.  The 844 KB
table is `8*844,000/N` bpb, so the break-even size is
`8*844,000/0.038 ≈ 178 MB`.  On the 79.5 KB install test the table alone
is 10.6 bpb.  It pays only on repos above ~178 MB.

## Failures to retire

| claim | why |
|---|---|
| event compression 0.9446 | omits the parse channel; real 1.3801 |
| pack probe 0.804 as a codec | free span ids; real 1.316 with parse |
| logdelta vs gzip | gzip is 2.6x/3.1x smaller on real logs |
| adaptive ByteArm vs gzip | 2.522 vs **1.671** on 756 KB code; gzip wins |
| template install 1.116 | table uncharged; break-even 178 MB |
| 1.004 north star | parse floor 1.088 > 1.004 |

## Read

- The recurring defect is the **uncharged table or parse**.  Charge it and
  the rank changes.
- The only products that survive on small inputs are the ones with no
  learned table: repo memory, repo delta, and the frozen trunk.
- The structural bitstreams are **capabilities**: exact digest, structural
  memory, generation.  They are not compression-ratio wins.
- The next cheap question is the trunk itself: does its 0.974 improve with
  context or degrade off-domain?  That is a ≤2 min inference run, no
  training.
