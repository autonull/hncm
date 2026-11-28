# TODO11 — template products and the exact memory suite

Status: 2026-11-28. Supersedes `TODO10.md` as the working plan. `TODO10`
stays as the record of B1/T0-T1d/TP1. `TODO9.md` is the research record.

## 0. Fresh context: start here

- `91 passed`; T3a small controls landed in this commit.
- Run `cd cml && uv run pytest tests` before touching anything.
- Read, in order: `TODO10.md` §2, `cml/reports/FILL-COPY.md`,
  `LITERAL-LM.md`, `LITERAL-LM-t3a-controls-d256-l12-s4000.md`,
  `LITERAL-LM-t3a-vocab64-d256-l12-s4000.md`, `TPACK.md`,
  `TPACK-SCORE.md`, `PACK-PROBE-*.md`, `REPO-DELTA.md`, and
  `products/template-pack/README.md`.
- Do **not** rerun T1a-T1d. Their rows are recorded.
- P2/T2/P1/T1e/RD1 are done. **T3a has a resource path**: event-only
  training on a shipped pack, 2.0M params/115 s. At 8 MB/5k, total 1.550
  vs trunk 0.974; event ids 1.027. Next: scale the event model/data.

The exact-memory products are green. The template line has a working
exact codec and a shipped product. The open work is productization,
install transfer, and two long-standing code tasks.

## 1. Shipped — do not regress

| product | command | measured | tests |
|---|---|---|---|
| repo-memory | `cml repo` | 80 files, 9.84 MB → 476,080 B = **20.7x** | `test_repo_memory.py` |
| repo global | `cml repo --global` | 80 files → 390,024 B = **25.2x** | manual |
| checkpoints | `cml repo --global --checkpoint 32` | 20.4x, 41 snapshots, access ≤31 | `test_repo_memory.py` |
| memory-mcp | `cml mcp --index` | 5 exact tools + `repo://` resources | `test_mcp.py` |
| patch-guard | `cml patch` | exact apply or hard error | `test_tools.py` |
| repo-delta | `cml repo-delta` | 22,830 → 266 B = **85.8x**, verified | manual |
| log-delta | `cml logdelta` | 27.3x raw; gzip wins the fair baseline | `LOG-DELTA-REAL.md` |
| pack-doctor | `cml pack fit` | 1,024 → 498 paying spans, mean 12.9 B | manual |
| verified copy | `cml copy-lm --verify-topk` | 38.6% at 100% exact, **1.56x** | `test_copylm.py` |
| template codec | `cml fill-copy` | exact; 0.122 B/B at 0.968 literals; 97.6% literal | `test_fillcopy.py` |
| Template Pack | `cml tpack` | 2,990 templates, 7,318 fills, 844 KB; search + provenance | `test_tpack.py` |

## 2. What the research established

- Exact copying is a **data-structure** problem: an 8-byte hash is a
  complete in-window proposer. The learned pointer is dominated.
- A fixed 2 MB pack reaches **78.4% coverage at 3.59x**; the pack is a
  required artifact, not a standalone compression claim.
- The useful template unit is **exact fixed syntax plus typed holes**:
  22.4% fixed, 27.8% holes, 4.58 B/decision, 29.7% of hole bytes are new
  slot combinations.
- The event model has a compositional signal: **4.8% new-combination
  accuracy vs 1.4% type-count**.
- The exact long-fill codec is at size parity on the blob (**0.122-0.126
  B/B**) and compute-cheap; the table charge is the remaining product
  term.
- Event-conditioned literals gain only **+0.0067 bpb** at 2.4M params; at
  10.3M params the sign flips to **-0.0373 bpb**. Event identity does not
  pay for literal bytes at these scales.
- T3a small control (10.3M, 4k steps): mixed **3.712** total bpb;
  same-size byte LM **3.369**; `-q2048` trunk **1.109**. Structure beats
  its ablated arm by 0.116 bpb but loses to a plain byte LM.
- The shipped product is **Template Pack**: exact structure, provenance,
  search. It is an audit/install artifact, not a compressor.

## 3. Plan (ordered)

0. **North star — byte-level code LM with exact structural memory.** The
   codebench on the `cml` source: 24.3% structural coverage, **17.6% fully
   exact held-out lines**, 1.69 B/decision, hybrid 1.186 bpb vs 1.143 for
   the byte trunk. This is the unique capability: exact repo structure at a
   near-parity literal cost. The next step is a trained code LM, not a
   codec.

1. **T3a — exact-structural code LM**. **Open; small control fails.**
   - 10.3M params, 4k steps, 2 MB train: mixed total **3.712** bpb;
     same-size byte LM **3.369**; `-q2048` trunk **1.109**. Gate miss by
     2.60.
   - Event ids beat the ablated arm (3.596) by 0.116, so structure
     carries signal, but the byte fallback is far too weak.
   - Vocab cap 64 at d256 x 12/4k recovers 0.166 of the 0.343 gap
     (**3.546** total) but is still 0.177 behind the byte control.
     Dilution is partial; the event objective still steals byte capacity.
   - A per-type dual head at d192 x 4/1k is worse: **3.790** vs 3.301
     tied and 3.281 byte. Reject the dual head at this budget.
   - Training budget at 2.4M: 1k mixed 3.301 vs byte 3.281 (+0.020);
     2k mixed **2.968** vs byte **2.970** (-0.002). The small gap
     closes with budget.
   - 10k at 10.3M is an **overfit**, not a budget test: mixed 6.680,
     byte 6.621 (40 passes over 2 MB). Do not add steps on this data.
   - Data scale at 10.3M/4k: 2 MB mixed 3.712 / byte 3.369 (gap 0.343);
     **8 MB mixed 1.661 / byte 1.639 (gap 0.022)**. Data closes the
     same-size gap; the trunk is still 0.552 ahead.
   - 48 MB at 4k is not a fair test: it is only 0.68 passes and OOMs at
     batch 32. A data test must scale steps with data.
   - **Resource path found**: `--events-only --pack <tpack>` trains only
     pack event ids against the frozen `-q2048` trunk. 2.0M params, 5k
     steps in 115 s, no OOM.
   - 8 MB/5k, shipped 1,024-unit pack: coverage 0.686, event **1.027**,
     literal **0.523**, total **1.550** vs trunk **0.974**. Event bpb
     trend: 2.12 -> 1.45 -> 1.17 -> 1.03.
   - Next: scale the event model or event data, not the byte model or a
     48 MB mixed run. The remaining gap is event prediction.
2. **P2 — Template Pack MCP + diff**. **Done.**
   - `cml tpack --diff` reports exact added/removed/changed template and
     fill sets; two equal packs diff to zero.
   - `cml mcp --pack` serves `template://` (list), `template://<name>`,
     and `template://<name>@<sha256>`; adds `pack_search`. The five repo
     tools are unchanged.
3. **T2 — install transfer**. **Done; literal gate passes.**
   - Within-repo disjoint split: A (16 files, 0.48 MB) builds the pack;
     B has 12 train and 6 held-out test files.
   - Literal bpb: empty 1.078, B own 0.917, A installed 0.915.
   - Install gain +0.163 bpb (gate 0.15); install is within 0.002 of B's
     own pack. Net bpb is -0.038 at flat 21-bit fill ids: short fills do
     not pay, the structure does.
   - Not yet a cross-project test; the pack table is not charged.
4. **T1e — literal scale** (GPU). **Done; stopped.**
   - 2.4M params (d192 x 4, 2k steps): **+0.0067 bpb**, miss.
   - 10.3M params (d256 x 12, 4k steps): **-0.0373 bpb**, miss.
   - Two scales miss; event identity does not pay for literal bytes.
     Stop the size claim and keep the pack product.
5. **P1 — pack-doctor end to end** (3 h). **Done; default fails.**
   - New path: `cml memory-probe --pack` parses held-out code with an
     installed pack and charges pack bytes once per file.
   - Shipped 1,024-span pack: total **0.804 bpb**, +0.461 vs trunk,
     -0.170 vs copy, 3.19x calls. Pass.
   - Plan command (`--id-bits 9 --min-len 8`): 498 spans, total **1.298**,
     coverage 0.142 -> fail. Short units carry 55% of coverage; the fit
     ranks with id costs that the free-id probe never pays.
   - Consistent free-id fit (`--id-bits 0 --min-len 2 --units 256`):
     5,625 B, total **0.884**, +0.381 vs trunk, -0.090 vs copy, 2.31x.
   - Next: choose one cost model and prune by marginal parse coverage,
     not independent span net.
6. **RD1 — repo-delta multi-file**. **Done.**
   - `cml repo-delta --repo R --before A --after B --out O` walks the
     tree and writes one container plus a JSON manifest.
   - `--sample 100` samples parent pairs, decodes, and checks every blob
     against the after tree.
   - Gate: **100/100 exact**; 689 files, 22.7 MB raw -> 2.75 MB delta
     (8.3x), 555 s CPU.
7. **PG1 — patch-guard breadth** (1 day). **Next.**
   - `git apply` mode, binary patches, 100 random diffs.
   - Gate: exact or a clear refusal, never a silent wrong byte.

## 4. Queue

| id | hypothesis | command | pass signal | cost |
|---|---|---|---|---|
| **T3a** | exact-structural code LM | `cml literal-lm --steps 4000 --d 256 --layers 12` | small control 3.712 vs trunk 1.109; open | diagnose byte fallback |
| ~~**P2**~~ | Template Pack over MCP | `cml tpack --diff` + MCP | **done; exact diff, list/read/search** | done |
| ~~**T2**~~ | pack install transfer | `cml tpack --score --pack a --repo b` | **done; +0.163 literal bpb, net -0.038** | done |
| ~~**T1e**~~ | literal model scales | `cml literal-lm --steps 4000 --d 256 --layers 12` | **done; +0.0067 / -0.0373, miss** | done |
| ~~**P1**~~ | fitted pack pays | `cml pack fit` + `memory-probe --pack` | **done; default 1.298 fails, free-id 256 0.884 passes** | done |
| ~~**RD1**~~ | multi-file repo delta | `cml repo-delta --sample 100` | **done; 100/100 exact, 8.3x** | done |
| **PG1** | patch-guard breadth | `cml patch --base --diff` | exact or refusal | 1 CPU-day |
| ~~**TP1**~~ | Template Pack | `cml tpack` | **shipped** | done |
| ~~**T1a-d**~~ | event/template pilots | `cml event-lm`, `literal-lm`, `fill-copy` | **recorded** | done |
| ~~**B1/B2**~~ | copy head / exact pack | `cml copy-lm` | **recorded; hash dominates** | done |

## 5. What not to do

- No more pointer capacity or pointer training; the hash dominates exact
  spans.
- Do not call the 844 KB Template Pack a compressor; name the pack and
  the table charge.
- Do not claim the 78.4% pack coverage without the 2 MB pack.
- Do not charge a repo table per 100 KB file; state the unit.
- No new base training; use the `-q2048` trunk.
- No 3-5 day run before a ≤1 h control passes.
- No claim without an exact round-trip or a digest.

## 6. Definition of done

T3a is the north star and is **not achieved**:
- 10.3M, full vocab: mixed **3.712**, byte LM **3.369**, trunk **1.109**.
- 9.7M, vocab 64: mixed **3.546**, still **0.177 behind** byte.
- 2.4M screens: tied 3.301, vocab 64 **3.273**, byte 3.281, dual head
  **3.790**.

No cheap head or vocabulary fix closes the gap. More training closes it
at 2.4M (1k: +0.020, 2k: -0.002), but 10k steps at 10.3M overfits
both arms on 2 MB. **More data closes the same-size gap**: at 4k,
2 MB gives mixed 3.712 / byte 3.369 (gap 0.343), while 8 MB gives
mixed **1.661** / byte **1.639** (gap 0.022). The trunk is still 0.552
ahead.

The resource blocker is solved: train only event ids against the shipped
pack and the frozen `-q2048` trunk. This costs 2.0M params and 115 s for
5k steps, with no OOM and no 48 MB mixed run. At 8 MB/5k the pack covers
0.686 of bytes; event ids cost 1.027 bpb, literals 0.523, total **1.550**
vs trunk **0.974**. Event bpb improves 2.12 -> 1.45 -> 1.17 -> 1.03 with
steps but flattens. The remaining T3a gap is **event prediction**, not
resources. Next: scale the event model or event data. Do not train the
byte model or a 48 MB mixed run.

## 7. Commands

```bash
cd cml
uv run pytest tests
uv run cml codebench --repo /home/me/hncm/cml --max-bytes 2000000
uv run cml tpack --repo /home/me/hncm/cml --out /tmp/cml.tpack --search "def "
uv run cml tpack --diff /tmp/a.tpack /tmp/b.tpack
uv run cml tpack --score --pack /tmp/a.tpack --repo /home/me/hncm/cml
uv run cml mcp --pack /tmp/a.tpack
uv run cml literal-lm --d 192 --layers 4 --steps 1000 \
  --max-fills 64 --no-byte --tag=screen-vocab64
uv run cml literal-lm --d 192 --layers 4 --steps 2000 \
  --no-ablated --tag=budget2k
uv run cml literal-lm --d 256 --layers 12 --steps 10000 \
  --no-ablated --tag=budget10k
uv run cml literal-lm --d 256 --layers 12 --steps 4000 \
  --train-bytes 8000000 --no-ablated --tag=data8m
uv run cml literal-lm --events-only --pack runs/a02-1024/artifacts/pack.bin \
  --d 192 --layers 4 --steps 5000 --train-bytes 8000000 \
  --test-bytes 756752 --tag=pack-events8m-5k
uv run cml literal-lm --d 192 --layers 4 --steps 1000 \
  --dual --no-byte --tag=screen-dual
uv run cml literal-lm --train-bytes 2000000 --test-bytes 100000 \
  --steps 4000 --seq 256 --d 256 --layers 12 --batch 32 \
  --tag=t3a-controls-d256-l12-s4000
uv run cml fill-copy --train-bytes 2000000 --test-bytes 100000 \
  --min-fill 16 --min-count 16 --max-n 10 --max-holes 2 --min-fixed 16
uv run cml event-lm --train-bytes 2000000 --test-bytes 100000 \
  --steps 500 --seq 128 --d 192 --layers 4 --batch 32
uv run cml pack fit runs/a02-1024/artifacts/pack.bin \
  --bpb 0.974 --id-bits 0 --min-len 2 --units 256 --out /tmp/pack-fit.bin
uv run cml memory-probe --pack /tmp/pack-fit.bin --copy-bpb 0.974
uv run cml memory-probe --oracle --bytes 756752 --sizes 256,1024,4096
uv run cml repo-delta --repo R --path P --before A --after B --out O
uv run cml repo-delta --repo R --before A --after B --out O   # whole tree
uv run cml repo-delta --repo R --sample 100 --seed 0          # verify gate
uv run cml patch --base B --diff D --expect E
```

## References

- `TODO10.md`: previous plan and the B1/T0-T1d/TP1 record.
- `TODO9.md` §15-16: copy-head and template-fill research.
- `cml/reports/TEMPLATES.md`, `EVENT-LM.md`, `FILL-COPY.md`,
  `LITERAL-LM.md`, `LITERAL-LM-t3a-controls-d256-l12-s4000.md`,
  `LITERAL-LM-t3a-vocab64-d256-l12-s4000.md`, `LITERAL-LM-screen-dual.md`,
  `LITERAL-LM-budget2k.md`, `LITERAL-LM-budget10k-d256-l12-s10000.md`,
  `LITERAL-LM-data8m-d256-l12-s4000.md`,
  `LITERAL-LM-pack-events8m-5k.md`, `LITERAL-LM-pack-events8m-1k.md`,
  `LITERAL-LM-events8m-full.md`, `TPACK.md`, `TPACK-SCORE.md`,
  `PACK-PROBE-*.md`, `REPO-DELTA.md`.
- `products/template-pack/README.md`: product surface and limits.
- `cml/reports/MCP.md`, `REPO-INDEX.md`, `PACK-FIT.md`.
- `cml/reports/COPY-LM-JOINT.md`: verified copy result.
