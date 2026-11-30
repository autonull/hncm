# P2 — pack adaptation: a 34 s fit attaches the repo domain

Status: 2026-11-30. Shipped CLI (`cml pointer-adapt`) and a measured
run. One seed. The 1,000-step 75:25 source-replay fit cuts the repo
payload cost by **21%** and leaves the source within 0.01 bpb; both
slices still round-trip exactly.

## What it is

A new domain (repo, API, schema) costs a **fit**, not a model run:

```
base cortex + installed pack
  -> 1,000 steps, 75% source windows / 25% target windows
  -> new run: same pack, adapted weights
  -> exact on both domains
```

The pack is unchanged; adaptation is weights plus a short replay. The
fit is the missing surface from the G5 experiment (`RESULTS-GATES.md`).

## Measurement

Run `pointer-adapt-repo-s1000-m75`, base
`concept-pointer-code-a512-s8000`, seed 0:

| knob | value |
|---|---|
| source | code corpus train (7.24 MB) |
| target | repo `.py` train (every 5th file held out) |
| mix | 0.75 source / 0.25 target, per step |
| steps | 1,000, batch 32, seq 256, lr 1e-4 |
| fit wall time | **34 s** |
| eval slices | code test 100,000 B; repo test 97,295 B |

| slice | before | after | delta | exact |
|---|---:|---:|---:|---|
| repo (target) | 1.6253 | **1.2866** | **−0.339** | yes |
| code (source) | 1.7986 | **1.7927** | −0.006 | yes |

- Target improves 21%; source does not regress.
- Both slices encode and decode **exact** with the same 512 pack.
- The metric here is **payload bpb** on fixed slices, not the charged
  bpb of G5 (1.586 -> 1.589 source, 1.997 -> 1.887 repo). Different
  accounting, same direction; the CLI is the reproducible artifact.

## Surface

```bash
cml pointer-adapt --base concept-pointer-code-a512-s8000 \
  --steps 1000 --mix 0.75 --out runs/adapt
cml pointer-codec verify --run adapt --in some_repo_file.py
```

JSON: `source_bpb` and `target_bpb` as `[before, after]`, `checks`
(`target`, `source`, `exact`), `pass`. Exit 1 on a failed check. The
fit stores `model.pt`, the same `lexicon.bin`, and `metrics.json`.

## Honest limits

- One seed, one target domain. The −0.339 is not a universal delta.
- Payload bpb is not charged bpb; pack bytes are unchanged and small
  (5,922 B), so the ranking is the same at this scale.
- The LoRA comparison was not rerun under this metric; the G5 result
  (LoRA 2.264 vs replay 1.887 charged) stands as recorded.
- Adaptation is not zero-shot: a new pack still needs a fit
  (`RESULTS-GATES.md`).
- `--mix` and `--steps` are knobs; 1k is the Pareto point in G5 (2k
  buys 0.036 on target and costs 0.031 on source).
