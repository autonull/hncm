# The negative: what this project falsified

Status: 2026-11-30. No new compute. Every number below is already in a
committed report; this file is the index of what failed and why.

A negative is a result. These are the branches that are closed.

## 1. Quality parity at scale — falsified

| arm | pointer | baseline | delta |
|---|---:|---:|---:|
| code, 5M params | 1.574 charged | 1.694 | **−0.120** (pass) |
| code, 20M params | 1.673 charged | 1.550 | **+0.123** (fail) |
| text, 20M params | 1.953 charged | 1.827 | **+0.127** (fail) |

The 5M win reverses at 20M on the same 7.24 MB split. Cause: the
pointer overfits (train 0.917, held-out 1.589) while the byte trunk
holds 1.550. Text never passed at any size.
Reports: `RESULTS-1H.md`, `RESULTS-CODE-20M.md`, `RESULTS-TEXT.md`.

**Conclusion:** at 7–10 MB of training data, the concept channel is not
a bpb win at scale. Do not claim one.

## 2. Compression — falsified

| arm | bytes | ratio |
|---|---:|---:|
| pointer 512 frame | 152,156 | 0.2011 |
| zstd -19 | 132,616 | 0.1752 |
| xz -9e | **129,916** | **0.1717** |

+14.6% versus xz, at 250x the encode time and ~11,000x the decode time.
Report: `cml/reports/CODEC-BASELINES.md`.

**Conclusion:** the codec is an audit format, not a compressor.

## 3. Zero-shot pack install — falsified

A repo-fit 512 pack scores 3.513 charged bpb on the repo holdout versus
1.997 for the code pack on the same bytes. The head is pack-specific.
A head-only fit recovers to 2.407; still worse. Report:
`RESULTS-GATES.md`, `cml/reports/TPACK-SCORE-CROSS.md`.

**Conclusion:** install is not a forward pass. It is a short fit.

## 4. Generation quality — falsified at 5–20M

Free sampling parses 2/32. `pointer.complete` returns a valid program
for 16/20 held-out headers, 3/20 with a statement; `pointer-genfit`
(3,000 steps, 102 s) reaches 20/20 statement bodies.
Reports: `RESULTS-COMPLETE.md`, `RESULTS-GATES.md`.

**Conclusion:** the cortex is a teacher-forced codec, not a valid-code
generator, at this scale.

## 5. Bigger packs — falsified as a win

| pack | copy | B/decision | shared bpb |
|---:|---:|---:|---:|
| 512 | 0.620 | 1.7334 | 1.586 |
| 1,024 | 0.721 | 1.988 | 1.858 |

More coverage costs 0.272 bpb. Report:
`cml/reports/POINTER-PACK1024.md`.

**Conclusion:** the 512 pack is the Pareto point at 5.2M params.

## 6. Repo holdout at 512 — below gate

0.556 copy at 1.654 B/decision against a 0.60 copy gate. The complete
policy (0.655 / 2.63) stays. Report: `cml/reports/POINTER-REPO.md`.

## What survives

Not a narrative, a list:

1. **Exact codec, shipped.** 0.620 copy, 1.7334 B/decision, exact on
   756,752 B (`cml/reports/POINTER-CODEC-a512.md`).
2. **Full attribution, shipped.** 436,560 tags, 148,944 copies, 0
   mismatches. CLI `pointer-codec verify|trace|generate` and the MCP
   `pointer_provenance` tool.
3. **Pack as data, shipped.** `pointer-pack ls|rm|diff`; a retired
   concept never enters the parse and the codec stays exact.
4. **Pack-sized adaptation.** 1,000 replay steps: source +0.003,
   target −0.110, both exact, ~90 s.
5. **One cortex, two duties.** Codec at 0.6269 copy and generation at
   100% tag coverage from the same weights (`RESULTS-NORTHSTAR.md`);
   the constrained completer returns a valid program for 16/20 headers
   and the fit for 20/20 statements (`RESULTS-COMPLETE.md`).

The north star was about a model whose vocabulary is an installable,
exact, attributable library. That part is real and shipped. The
quality claim attached to it is not.
