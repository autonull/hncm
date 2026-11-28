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
- First task: **T3b, event-model scale** on the shipped pack. The resource
  path exists; the remaining gap is event prediction.

The exact-memory products are green. The north star (a byte code LM with
exact structural memory at near-parity cost) is open, and the blocker is now
the event model, not memory, vocabulary, or GPU capacity.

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

0. **North star — byte code LM with exact structural memory.** The codec
   already gives 17.6% fully exact held-out lines and 0.686 pack coverage on
   the 756 KB test. The missing piece is a trained event model that predicts
   pack ids near the id budget, with a frozen byte trunk as fallback.
1. **T3b — event-model scale** (GPU, ≤30 min). **Next.**
   - `cml literal-lm --events-only --pack runs/a02-1024/artifacts/pack.bin
     --d 384 --layers 8 --steps 5000 --train-bytes 8000000
     --test-bytes 756752 --tag=pack-events8m-d384`.
   - Gate: event bpb ≤0.45, total ≤1.004, coverage still 0.686.
   - 14.6M params; about 3 GPU-min. If it misses, go to T3c.
2. **T3c — factorized event output** (GPU, ≤1 h), only if T3b misses.
   - Predict a pack-unit prefix/template first, then the fill suffix; or a
     hierarchical 1,024-way code. Gate: same total budget.
   - Do not add byte-model training or enlarge the trunk.
3. **T3d — event data scale**, only if T3b improves but needs more data.
   - 32 MB train, 5k–10k event steps; measure event bpb vs passes.
   - Gate: event bpb ≤0.45; no byte-model run.
4. **P1b — pack-probe charge parity**.
   - Charge pack table bytes in `PACK-PROBE-*.md`; recheck 0.804 + table.
   - Gate: still ≤1.004 total.
5. **PG1 — patch-guard breadth** (CPU, 1 day).
   - `git apply` mode, binary patches, 100 random diffs.
   - Gate: exact or a clear refusal, never a silent wrong byte.
6. **RD1b — pack install across projects** (CPU/GPU, 1 day).
   - Pack on repo A, parse repo B; compare literal bpb to B's own pack.
   - Gate: ≥0.15 bpb; parse exact.
7. **T3e — integrate** if T3b/T3c pass.
   - Event model + pack + frozen trunk behind one command; exact decode
     round-trip and a digest.

## 4. Queue

| id | hypothesis | command | pass signal | cost |
|---|---|---|---|---|
| **T3b** | event model scales | `cml literal-lm --events-only --d 384 --layers 8` | event ≤0.45, total ≤1.004 | 30 min |
| **T3c** | factorized event output | hierarchical event ids | same budget | 1 h |
| **T3d** | event data scales | 32 MB event train | event ≤0.45 | 1 h |
| **P1b** | pack table charged | `memory-probe --pack` + table | total ≤1.004 | 3 h |
| **PG1** | patch-guard breadth | `cml patch --base --diff` | exact or refusal | 1 CPU-day |
| **RD1b** | cross-project install | `cml tpack --score --pack a --repo b` | ≥0.15 bpb, exact | 1 day |
| **T3e** | integrated product | one command + digest | exact round-trip | 2 days |

## 5. What not to do

- No 48 MB mixed-vocab run; it needs ~24k steps and OOMs at batch 32.
- No more vocabulary caps or per-type dual heads; both were screened and miss.
- No more byte-model training; the frozen `-q2048` trunk is the byte fallback.
- No new base training; use the frozen trunk.
- No claim without an exact round-trip, a digest, or the pack table charged.
- Do not call the 844 KB Template Pack a compressor; it is the structure.
- No large run before a ≤30 min control passes.

## 6. Definition of done

The north star is done when one command trains the event model on a shipped
pack, charges pack table bytes once, and reports total bpb ≤1.004 on the
756 KB held-out test with exact round-trip and ≥15% fully exact lines.
If T3b/T3c/T3d all miss event bpb ≤0.45, record the template line as a
compute/audit product and keep the exact memory suite as the main product.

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
  --d 192 --layers 4 --steps 5000 --train-bytes 8000000 \
  --test-bytes 756752 --tag=pack-events8m-5k
uv run cml literal-lm --events-only --pack runs/a02-1024/artifacts/pack.bin \
  --d 384 --layers 8 --steps 5000 --train-bytes 8000000 \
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
