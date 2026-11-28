# TODO12 — train the structure, not the bytes

Status: 2026-11-28. Supersedes `TODO11.md` as the working plan.
`TODO11.md` is the record of P2/T2/P1/T1e/RD1, the data-scale runs, and the
event-only resource path. `TODO9.md` is the research record.

## 0. Fresh context: start here

- `91 passed`; last code commit `6fc9c4f`.
- Run `cd cml && uv run pytest tests` before touching anything.
- Read, in order: `TODO11.md` §3, `cml/reports/
  LITERAL-LM-pack-events8m-5k.md`, `LITERAL-LM-data8m-d256-l12-s4000.md`,
  `PACK-PROBE-full.md`, `TPACK-SCORE.md`, and
  `products/template-pack/README.md`.
- Do **not** rerun T1a-T1e or the 48 MB mixed model. Their rows are closed.
- First task: **T3b, event-model scale** on the shipped pack. Run the 6 s
  smoke first; the resource path exists, and the remaining gap is event
  prediction.
- Experiment discipline: after every code change, run the smoke in §7 before
  any training claim. Change one variable per run, use the learning curve,
  and do not launch blind sweeps or repeat a run without a new hypothesis.

The exact-memory products are green. The north star is close: total
**1.550** vs target **1.004**; literal bytes are already **0.523**, and the
only large term is event prediction at **1.027** against a 0.45 budget.
The event curve is still steep (2.12 → 1.45 → 1.17 → 1.03 at 10 → 200 →
1k → 5k steps), so this is a tuning/architecture/data problem, not a wall.
Treat misses as defects or unlucky hyperparameters first, then fix them.

## 1. Shipped — do not regress

| product | command | measured | tests |
|---|---|---|---|
| repo-memory | `cml repo` | 80 files, 9.84 MB → 476,080 B = **20.7x** | `test_repo_memory.py` |
| repo global | `cml repo --global` | 80 files → 390,024 B = **25.2x** | manual |
| checkpoints | `cml repo --global --checkpoint 32` | 20.4x, 41 snapshots, access ≤31 | `test_repo_memory.py` |
| memory-mcp | `cml mcp --index` | 5 exact tools + `repo://` resources | `test_mcp.py` |
| patch-guard | `cml patch` | exact apply or hard error | `test_tools.py` |
| repo-delta | `cml repo-delta` | 100/100 pairs exact, 8.3x | `REPO-DELTA.md` |
| log-delta | `cml logdelta` | 27.3x raw; gzip wins the fair baseline | `LOG-DELTA-REAL.md` |
| pack-doctor | `cml pack fit` | 1,024 → 498 paying spans, mean 12.9 B | `PACK-FIT.md` |
| verified copy | `cml copy-lm --verify-topk` | 38.6% at 100% exact, **1.56x** | `test_copylm.py` |
| template codec | `cml fill-copy` | exact; 0.122 B/B at 0.968 literals | `test_fillcopy.py` |
| Template Pack | `cml tpack` | 2,990 templates, 7,318 fills, 844 KB | `test_tpack.py` |
| pack MCP + diff | `cml tpack --diff`; `cml mcp --pack` | exact diff; `template://` + `pack_search` | `test_tpack.py`, `test_mcp.py` |
| install transfer | `cml tpack --score` | +0.163 literal bpb; net -0.038 | `TPACK-SCORE.md` |
| pack probe | `cml memory-probe --pack` | 0.804 total bpb; free ids | `PACK-PROBE-full.md` |

## 2. What the research established

- Exact copying is a **data-structure** problem; the hash dominates learned
  pointers. The pack is the structural memory, not a compressor.
- The structural interface reaches **same-size parity** when data grows:
  2 MB mixed 3.712 / byte 3.369 (gap 0.343); 8 MB mixed 1.661 / byte
  1.639 (gap 0.022).
- Ten thousand steps at 2 MB overfit both arms (6.680 / 6.621); more steps
  on fixed data are not a budget test.
- The north star must compare to the `-q2048` trunk: 1.109 on the 100 KB
  codebench slice, 0.974 on the 756 KB pack-probe slice.
- **Resource path:** train event ids only, against the shipped 1,024-unit
  pack, with the frozen trunk for literals. 2.0M params, 5k steps, 115 s,
  no OOM.
- At 8 MB/5k: coverage 0.686, event **1.027** bpb, literal **0.523**,
  total **1.550** vs trunk **0.974**. Event bpb falls 2.12 → 1.45 → 1.17
  → 1.03 but flattens.
- The north-star budget is total ≤1.004 bpb (trunk + 0.03). The event model
  must therefore cost ≤0.45 bpb at this coverage. It costs 1.03.

## 3. Plan (ordered)

0. **North star — byte code LM with exact structural memory.** Target:
   total ≤**1.004 bpb** on the 756 KB test (trunk 0.974 + 0.03), exact
   round-trip, ≥15% fully exact lines.
   - Current: total **1.550** (event 1.027 + literal 0.523), coverage 0.686.
   - The literal term is already in budget. Only the event term must fall
     from 1.027 to ≤0.45. That is the whole remaining problem.
0. **T3b0 — smoke** (≤1 min, every code change). **Next.**
   - 200 KB train, 100 KB test, d64 × 1, 10 steps, the shipped pack.
   - Asserts parse/target alignment, short-stream clamp, report write, and
     frozen-trunk load. No bpb claim.
1. **T3b — event-model scale** (GPU, ≤30 min). **Next after smoke.**
   - `--events-only --pack a02-1024 --d 384 --layers 8 --steps 5000
     --train-bytes 8000000 --test-bytes 756752`.
   - Gate: total ≤1.004, event ≤0.45, coverage still 0.686.
   - 14.6M params; about 3 GPU-min. One run, not a sweep.
2. **T3b2 — learning curve and targeted hyperparameters**, if T3b misses.
   - First one longer run: 10k steps. Only if event bpb is still falling,
     try one variable at a time (lr, then batch, then seq). Use seed variance.
   - Do not run a grid. Stop a branch when the curve flattens.
   - Inspect defects: target shift, duplicate/ambiguous pack ids, unknown
     fills, literal-mask alignment, trunk charge, event boundaries.
3. **T3c — factorized event output**, if T3b/T3b2 miss.
   - Predict a template/cluster first, then the fill suffix; or a
     hierarchical 1,024-way code. Gate: total ≤1.004 at equal steps.
4. **T3d — event data scale**, if T3b improves but needs data.
   - 16 MB and 32 MB event streams; 5k-20k steps; same gate.
   - Measure event bpb vs passes; do not retrain bytes.
5. **T3e — context-aware event model**, if event identity is ambiguous.
   - Feed file path, previous event, and pack path into the event input;
     the current model sees only the flat event stream.
   - Gate: same total budget; coverage must not fall.
6. **T3f — model scale**, only after a small pass.
   - d512×12 (~15M) then 30-60M on the full 48 MB corpus.
7. **T3g — integrate** after T3b-T3f pass.
   - Event model + shipped pack + frozen trunk behind one command;
     exact decode round-trip and a digest.
8. **P1b/PG1/RD1b** — charge the pack table, patch-guard breadth,
   cross-project install. These are product hardening, not the blocker.

## 4. Queue

| id | hypothesis | command | pass signal | cost |
|---|---|---|---|---|
| **T3b0** | smoke after every change | 200 KB/100 KB, d64×1, 10 steps | parse + report exact | 1 min |
| **T3b** | event model scales | `literal-lm --events-only --d 384 --layers 8` | total ≤1.004 | 30 min |
| **T3b2** | curve, one variable | 10k, then lr/batch/seq | event still falling or gate | 2 h |
| **T3c** | factorized event output | template→fill head | total ≤1.004 | 1 h |
| **T3d** | event data scales | 16/32 MB event train | event ≤0.45 | 2 h |
| **T3e** | context-aware events | path + previous event | total ≤1.004 | 2 h |
| **T3f** | model scale | d512×12 → 30-60M | total ≤1.004 | GPU-day |
| **T3g** | integrated product | one command + digest | exact round-trip | 2 days |
| **P1b** | pack table charged | `memory-probe --pack` + table | total ≤1.004 | 3 h |
| **PG1** | patch-guard breadth | `cml patch --base --diff` | exact or refusal | 1 CPU-day |
| **RD1b** | cross-project install | `cml tpack --score --pack a --repo b` | ≥0.15 bpb, exact | 1 day |

## 5. What not to do

- No 48 MB mixed-vocab run; it needs ~24k steps and OOMs at batch 32.
- No more full-vocab byte training; the frozen `-q2048` trunk is the byte
  fallback.
- No more vocabulary caps or per-type dual heads as the main path; they were
  screened at one budget, which does not close a mechanism.
- No new base training; use the frozen trunk.
- No claim without an exact round-trip, a digest, or the pack table charged.
- Do not condemn event prediction from one miss. Check the learning curve,
  hyperparameters, and defects before changing the mechanism.

## 6. Definition of done

The north star is done when one command trains the event model on a shipped
pack, charges pack table bytes once, and reports total bpb ≤1.004 on the
756 KB held-out test with exact round-trip and ≥15% fully exact lines.

Persist through the ladder: T3b0 → T3b → T3b2 → T3c → T3d → T3e → T3f.
Every code change gets the smoke first. Do not call the line closed until
each mechanism has had a matched-budget control and the event learning curve
has flattened. Keep the exact memory suite and pack as shipping products
while the event model improves.

## 7. Commands

```bash
cd cml
uv run pytest tests
uv run cml codebench --repo /home/me/hncm/cml --max-bytes 2000000
uv run cml tpack --repo /home/me/hncm/cml --out /tmp/cml.tpack --search "def "
uv run cml tpack --diff /tmp/a.tpack /tmp/b.tpack
uv run cml tpack --score --pack /tmp/a.tpack --repo /home/me/hncm/cml
uv run cml pack fit runs/a02-1024/artifacts/pack.bin --out /tmp/pack-fit.bin
uv run cml memory-probe --pack runs/a02-1024/artifacts/pack.bin \
  --bytes 756752 --copy-bpb 0.974
uv run cml literal-lm --events-only --pack runs/a02-1024/artifacts/pack.bin \
  --d 64 --layers 1 --heads 4 --steps 10 --batch 4 --seq 64 \
  --train-bytes 200000 --test-bytes 100000 --tag=events-smoke
uv run cml literal-lm --events-only --pack runs/a02-1024/artifacts/pack.bin \
  --d 192 --layers 4 --steps 5000 --train-bytes 8000000 \
  --test-bytes 756752 --tag=pack-events8m-5k
uv run cml literal-lm --events-only --pack runs/a02-1024/artifacts/pack.bin \
  --d 384 --layers 8 --heads 8 --steps 5000 --train-bytes 8000000 \
  --test-bytes 756752 --tag=pack-events8m-d384
uv run cml repo-delta --repo R --sample 100 --seed 0
uv run cml patch --base B --diff D --expect E
```

## References

- `TODO11.md`: P2/T2/P1/T1e/RD1, data scale, event-only resource path.
- `TODO10.md`: previous plan and the B1/T0-T1d/TP1 record.
- `TODO9.md` §15-16: copy-head and template-fill research.
- `cml/reports/TEMPLATES.md`, `EVENT-LM.md`, `FILL-COPY.md`,
  `LITERAL-LM.md`, `LITERAL-LM-pack-events8m-5k.md`,
  `LITERAL-LM-data8m-d256-l12-s4000.md`, `TPACK.md`,
  `TPACK-SCORE.md`, `PACK-PROBE-*.md`, `REPO-DELTA.md`.
- `products/template-pack/README.md`: product surface and limits.
