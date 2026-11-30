# E0 text control: the concept channel loses parity on enwik8

Status: 2026-11-30. One seed, one split, a 20M matched pair. This is the
G0 text arm of E0; it fails at equal parameters and at equal FLOPs.

## Setup

Same corpus for both arms: the first 10 MB of enwik8 (sha `5985c81c39d9`),
a contiguous 9 MB train / 1 MB held-out split. Seq 256, batch 32, 6000
steps, lr 3e-4, seed 0. The pointer uses the shipped recipe: 512-unit
pack, n-gram span input, joint head, 448-d, 8 layers, last-chunk frame.
The byte trunk is `cml base` on the same bytes.

| arm | params | bpb | charged bpb | B/decision | copy |
|---|---:|---:|---:|---:|---:|
| byte trunk d320 l7 | 8.79 M | 1.8632 | 1.8632 | 1.000 | — |
| byte trunk d448 l9 | 21.94 M | **1.8268** | **1.8268** | 1.000 | — |
| pointer 512 pack | 20.02 M | 1.8659 teacher / 1.9221 frame | **1.9534** | 1.827 | 0.730 |

- The pointer's charged bpb is frame payload + frame header; the
  3,909 B header embeds the 3,859 B pack.
- Full 1,000,000 B round-trip is exact; 0.730 of the bytes are verified
  pack spans; 277,316 spans.
- The pointer makes 0.547 decisions/byte, **1.83x fewer** than the byte
  trunk. At 20.02 M params that is 10.96 M param-equivalents per byte.

## Gate

`G0 text parity: charged bpb <= equal-FLOPs baseline + 0.03`

| basis | baseline | +0.03 | pointer | verdict |
|---|---:|---:|---:|---|
| equal params (21.94 M) | 1.8268 | 1.8568 | 1.9534 | **FAIL +0.127** |
| equal FLOPs (10.96 M, interpolated) | 1.8544 | 1.8844 | 1.9534 | **FAIL +0.099** |
| equal FLOPs, teacher metric only | 1.8544 | 1.8844 | 1.8659 | pass |

The equal-FLOPs baseline is the log-linear interpolation between the two
byte points (8.79 M / 1.8632 and 21.94 M / 1.8268) at the pointer's
10.96 M param-equivalent. The interpolation is a two-point estimate, not
a third measured run.

## Verdict

- The concept channel does **not** reach text parity when the pack is
  charged. E0 fails on both axes: on code the 5M win also reverses at
  20M (`RESULTS-CODE-20M.md`). The equal-quality claim is dead at
  7-10 MB of training data; keep the exact-memory products.
- Copy coverage is not the problem: 73% of enwik8 bytes are verified
  pack spans, higher than the 62% on code. The byte trunk prices those
  spans slightly better than the pointer's per-decision cost.
- On code at 5M the same codec is 0.120 bpb better on two seeds with
  1.73x fewer decisions (`RESULTS-1H.md`), but the sign reverses at
  20M. Text is the predicted failure mode, not a new one.
- This does not reopen typed holes or the librarian. E1 stays gated on
  the code path; text stays a control.

## Caveats

- One seed, one 6000-step fit. The pointer rotates over 8 parse streams;
  the byte arms see every byte. Training compute is not matched.
- The pointer is 20.02 M and the compared byte baseline is 21.94 M
  (9% more); the 8.79 M baseline is a different preset, used only for
  the FLOPs interpolation.
- The gate is reported on charged bpb (the product budget). The
  teacher-forced estimate (1.8659) is 0.039 above the equal-param
  baseline and would pass only the equal-FLOPs variant.

## Reproduce

Runs (local, gitignored): `runs/concept-pointer-enwik8_10m-p20m-s6000`,
`runs/base-byte-10m-s0`, `runs/base-byte-20m-s0`.

```bash
cd cml
uv run cml base --params 10000000 --steps 6000 --corpus enwik8_10m
uv run cml base --params 20000000 --steps 6000 --corpus enwik8_10m
uv run cml train --units codec --corpus enwik8_10m --model pointer \
  --params 20000000 --active 512 --steps 6000 --concept-seq 256 --batch 32
uv run cml pointer-codec roundtrip --run concept-pointer-enwik8_10m-p20m-s6000
```
