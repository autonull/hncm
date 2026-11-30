# TODO14 — the installed-pack pointer policy

Status: 2026-11-30. Milestone ledger, not the goal. The goal is
`colib/README.md`; this file serves it. `TODO13.md` is the record of
T1-T11. T12 shipped: the 512 pointer codec is an organ of the L0
realizer. The event-fill LM is retired. The product is the raw-byte
content pointer over an installed, trained pack. E0 is DONE and negative
at 20M on both code and text; the equal-quality LM claim is dead at
7-10 MB of training data. The exact 512 codec survives as a
auditable codec, not a compressor (`cml/reports/CODEC-BASELINES.md`).
T13 repo 512 copies 0.556 (gate fail); T12b 1,024 buys copy at
+0.272 bpb (keep 512). The 512 pack is the Pareto point. All planned
items are closed. P1-P4, P6, and P8 shipped; P5 is not packaged. The
north star is now complete under a constrained decoder: one cortex
codes and completes a valid program (`RESULTS-COMPLETE.md`). The
generation fit ships (`pointer-genfit`): statement bodies 0/20 ->
20/20. The remaining work is P9's paper and semantic correctness, not
a decoder fix. See §7.

## 0. Fresh context

- `119 passed`; run `cd cml && uv run pytest tests` before touching code.
- Read, in order: `colib/README.md` (the goal); this file;
  `colib/RESULTS-1H.md`; `colib/RESULTS-CODE-20M.md`;
  `colib/RESULTS-TEXT.md`;
  `reports/POINTER-CODEC-a512.md`; `cml/pointer.py`, `cml/codec.py`,
  `cml/tpack.py`, `cml/mcp_server.py`.
- The 512 run is local: `runs/concept-pointer-code-a512-s8000/`
  (`runs/` is gitignored). The committed report holds the numbers.
- The event-fill LM's 0.118 byte-weighted top-4 is a representation
  failure: it never sees the raw bytes. Do not reopen it.

## 1. Definitions

- **copy fraction**: file bytes emitted as a verified pack span / all
  bytes. The arithmetic codec copies every parse span; the top-4 mode
  copies only the verified top-4 spans.
- **top-k byte**: among span bytes, the fraction whose exact unit is in
  the model's top-k. It is the proposal diagnostic, not the copy
  fraction.
- **B/decision**: bytes / (span decisions + literal bytes). A span index
  is one decision; a literal byte is one decision. This is the product
  budget, not bpb.
- **exact**: round-trip SHA; the encoder verifies every span; the decoder
  resolves the index; the byte trunk codes literals.

## 2. The frontier (held-out code, 756,752 B)

| pack | mode | copy fraction | top-4 byte | B/decision |
|---|---|---|---:|---:|
| 256 | arithmetic | 0.453 | 0.722 | 1.478 |
| 256 | top-4 + literal | 0.326 | 0.722 | 1.280 |
| 512 | arithmetic | **0.617** | 0.710 | **1.733** |
| 512 | top-4 + literal | 0.438 | 0.710 | 1.400 |
| 1024 | zero-shot | 0.718 | 0.171 | — |
| complete policy (repo) | zero-training | 0.655 | — | 2.63 |

- Under a **2.0 B/decision** product budget, the 512 arithmetic codec is
  the winner: **0.617 copy at 1.733**.
- The table's copy is `eval_topk` target coverage: it excludes the first
  element of each 256-element window. The T12 frame counts every emitted
  span: **0.620 copy at 1.7334**. Both clear the gate.
- The complete policy copies 0.655 but costs 2.63; it fails the 2.0
  budget. It is a different corpus; T13 makes the comparison on one
  corpus.
- The 256 pack copies 0.453 at 1.478; lower copy.
- The 512 top-4 mode copies less (0.438) because the misses fall back to
  literals. It is a selection diagnostic, not the codec.
- Zero-shot pack installs lose (512: 0.256 exact; 1024: 0.123). The pack
  must train.

## 3. The policy

```
raw bytes -> greedy parse against the installed 512-unit pack
          -> for each span, the content pointer scores the 512 units
          -> the encoder verifies and emits the index
          -> the byte trunk codes literal bytes
          -> exact round-trip
```

- The pack is 512 content-addressed units. A new unit costs no
  parameters; install is a forward pass over its bytes.
- The arithmetic codec is the product: it copies every parse span.
- The top-4 verified mode is the fallback/selection diagnostic: 2 bits
  per verified span, literal bytes otherwise.
- The 512 arithmetic price is 1.7334 B/decision at 0.620 copy.

## 4. Plan (ordered)

1. **T12 — ship the 512 pack. DONE (2026-11-29).**
   - Wired the trained 512 pointer model/lexicon into
     `cml pointer-codec` (`roundtrip`, `encode`, `decode`) and the MCP
     `pointer_roundtrip` tool; the Template Pack path is unchanged.
   - Gate passed: 756,752 B held-out code round-trip exact, 0.620 frame
     copy, 1.7334 B/decision (1.733 at 3 dp).
   - Report: `reports/POINTER-CODEC-a512.md`.
   - Do not retrain; the run is `runs/concept-pointer-code-a512-s8000`.
2. **E0 — parity at equal scale. DONE (2026-11-30), FAIL at 20M.**
   - **5M code: PASS.** q512 at 1.574 charged bpb mean (two seeds)
     vs 1.694; the strong −0.10 gate holds
     (`colib/RESULTS-1H.md`).
   - **Code 20M: FAIL.** The 21.94M byte trunk is 1.550; the 20.14M
     q512 pointer is 1.673 charged (+0.123), so the 5M sign reverses.
     The pointer overfits the 7.24 MB split (train 0.917, held-out
     1.589). Report: `colib/RESULTS-CODE-20M.md`.
   - **Text 20M: FAIL.** 1.953 vs 1.827 (+0.127 equal-param, +0.099
     equal-FLOPs), exact round-trip at 0.730 copy
     (`colib/RESULTS-TEXT.md`).
   - **Verdict:** the equal-quality LM claim is dead at 7-10 MB of
     training data. Keep P1 exactness, P2 pack adapter, P3 provenance;
     publish the negative, and gate
     off E1/E2 on this axis. The 512 codec still ships as a
     auditable codec (0.620 copy, 1.7334 B/decision, exact), not a
     compressor: it is 14.6% larger than xz -9e.
3. **T13 — repo holdout. DONE (2026-11-30), FAIL on copy.**
   - This is a data point for the exact codec product (P1), not an
     equal-quality claim; see `colib/README.md` §7.
   - Result: 512-unit repo pack, 5,922 B, 8k steps, 5.21M params.
     Parse coverage **0.556**, **1.654 B/decision**, 97,295 B exact
     round-trip, frame 2.558 payload / 3.049 shared bpb. Gate
     (copy >=0.60 at <=2.0): **FAIL on copy by 0.044**; B/decision
     passes.
   - Report: `reports/POINTER-REPO.md`; run
     `runs/pointer-repo-a512-s8000` (local).
   - The complete policy (0.655 / 2.63) stays. The repo's identifiers
     are more diverse than the code corpus; 512 units do not cover
     them. The 1,024 pack is the next lever (T12b).
   - Corpus: every 5th `.py` under `cml/` (20 train / 5 held-out;
     761,437 B / 97,295 B). The split lives in `repo_corpus`.
   - Do not install the code-corpus pack on the repo; RD1b shows that
     cross-project install misses. Fit the repo pack.
4. **T12b — 1,024 pack. DONE (2026-11-30), FAIL. Keep 512.**
   - 5.21M, 8k steps, seed 0, d256 l6. Coverage **0.721** (up from
     0.620) but **1.988 B/decision** and **1.858 shared bpb**.
   - Registered gate: copy PASS, B/decision 1.988 > 1.7334 FAIL.
     Re-registered gate: copy PASS, charged 1.858 > 1.586 FAIL
     (+0.272). Full 756,752 B round-trip exact.
   - Cause: the same 5.21M model scores twice the symbols; more copy
     does not buy a cheaper codec. A larger pack needs a larger
     pointer, which is a different arm. Report:
     `reports/POINTER-PACK1024.md`.
5. **T7 — copy gate. CLOSED (2026-11-30), superseded.**
   The `COPY-LM-JOINT` gate (0.386 coverage at 100% precision and
   1.56x) cuts verification checks, but it copies less than the 512
   pointer (0.620) and does not move the product. Do not run it.
6. **Closed — do not rerun.**  T9a/T9b (event fill pointer; negative),
   T5 (MCP/patch/resume), RD1b (cross-project install; +0.091 miss),
   T8/T10 (arity-n and policy record), T3 (compression; retired).
7. **Remaining work (outside this ledger).**
   - P2: **DONE (2026-11-30).** `pointer-pack ls|rm|diff` edit the
     installed pack as data; a retired pack verifies exact with 0
     mismatches and the retired ids never enter the parse. The fit
     ships too: `pointer-adapt` (1,000 steps, 34 s) moves repo payload
     bpb 1.625 -> 1.287 (−21%) with source 1.799 -> 1.793, both exact
     (`colib/RESULTS-ADAPT.md`).
   - North star: **DONE (2026-11-30), constrained.** `RESULTS-NORTHSTAR.md`:
     one cortex codes (0.6269 copy) and samples (100% tagged) from the
     same weights; 113,697 tags, 0 mismatches; 90 s pack fit.
     `pointer-codec verify` is the one-command gate.
   - P4: **DONE (2026-11-30).** `pointer.complete` prices the model's
     own structural closer in a beam and penalises recent repeats; every
     returned program parses. Base: **16/20** valid, 3/20 statement.
     `pointer-genfit` (3,000 steps, 102 s, docstring-free train) moves
     statement bodies to **20/20** (10/10 on a second set; hole
     prompts 9/10 new statements) with 0 tag mismatches and exact
     round-trip. `pointer-codec complete`, `pointer-gate` (20/20,
     188.2 s), and MCP `pointer_complete` are the surfaces. Report:
     `colib/RESULTS-COMPLETE.md`.
   - P3: **DONE (2026-11-30).** `pointer-codec trace` and the MCP
     `pointer_provenance` tag every span `copy@pack-offset` or
     `~neural`. On the 756,752 B slice: 436,560 tags, 148,944 copies,
     0 mismatches against the pack.
   - P1/P5: do not package as compression or speed. The codec is
     11,000x slower than zstd and 14.6% larger than xz; the audit path
     is P3.
   - P8: **DONE (2026-11-30).** `pointer-novelty` prices a file with
     the installed pack: 1.59-1.81 payload bpb in-domain vs 4.11 on
     enwik8 (2.27x), exact (`colib/RESULTS-NOVELTY.md`).
   - P9: **DONE (2026-11-30).** `colib/RESULTS-NEGATIVE.md` indexes
     every falsified claim: scale, compression, zero-shot install,
     generation, and pack size. The ledger is complete.
   - Not planned: E1 holes, E2 librarian, 2,048 packs, DPO.

## 5. Commands

```bash
cd cml
uv run pytest tests
uv run cml pointer-codec roundtrip --run concept-pointer-code-a512-s8000 \
  --min-copy 0.617 --max-bpd 1.734
uv run cml pointer-codec complete --run concept-pointer-code-a512-s8000 \
  --prompt 'def f(x):'
uv run cml pointer-genfit --steps 3000
uv run cml pointer-gate --run concept-pointer-genstrip-a512-s3000
uv run cml pointer-adapt --steps 1000
uv run cml pointer-novelty --in tests/test_mcp.py --baseline tests/test_mcp.py
uv run cml pointer-topk --run concept-pointer-code-p5m-s8000
uv run cml pointer-topk --run concept-pointer-code-a512-s8000
uv run cml train --units codec --corpus enwik8_10m --model pointer \
  --params 20000000 --active 512 --steps 6000 --concept-seq 256 --batch 32
uv run cml base --params 10000000 --steps 6000 --corpus enwik8_10m
uv run cml base --corpus code --params 20000000 --steps 6000
uv run cml train --units codec --corpus code --model pointer \
  --params 20000000 --active 512 --steps 8000 --concept-seq 512 --batch 32
uv run cml pointer-codec roundtrip --run concept-pointer-code-p20m-s8000
uv run cml pointer-repo --steps 8000 --active 512
uv run cml train --units codec --corpus code --model pointer \
  --params 5000000 --active 1024 --steps 8000 --concept-seq 256 --tag a1024
```

The 512 training recipe (8k steps, ~4.5 min GPU; the saved run):

```bash
cd cml && uv run python - <<'PY'
import cml, codec, pointer, torch
corpus = cml.code_corpus()
full = codec.build_lexicon(corpus.train, 8192, 16, 16)
lex = codec.Lexicon(full.units[:512])
cfg = pointer.PointerConfig(
    d=256, layers=6, heads=8, seq=256, active=512,
    steps=8000, span="ngram", head="joint",
)
torch.manual_seed(0)
model, losses = pointer.train_pointer(
    pointer.elements(corpus.train, lex), lex.units, cfg
)
print(pointer.eval_topk(model, corpus.test[:756752], lex))
PY
```

## 6. What not to do

- **No event-fill softmax as the north-star path.**  It drops the raw
  bytes; an installed 256-fill pack still gives 0.118 byte-weighted
  top-4.  The raw-byte pack gives 0.710.
- **No untrained pack install.**  512 zero-shot gives 0.256 exact; the
  trained 512 gives 0.438.  The arithmetic copy is 0.617.
- **No sweep of pack sizes.**  1,024 is one paid option after T12.
- **No bpb as the objective.**  The budget is B/decision.
- **No DPO.**  It collapses; the selector is the installed pack.
- **No claim that the top-4 mode is the codec.**  It is a diagnostic;
  the arithmetic codec copies every span.

## 7. Success criteria

| milestone | screen | confidence | if it fails |
|---|---|---|---|
| T12 ship 512 (DONE) | exact round-trip; 0.620 copy; 1.7334 B/decision | high | codec wiring bug |
| E0 text control (DONE, FAIL) | charged bpb <= baseline + 0.03 at 20M on enwik8 | high | claim dead at this scale |
| E0 code 20M pair (DONE, FAIL) | code gate holds at scale | high | claim stays at 5M |
| E0 verdict (DONE) | 20M parity on code and text | high | keep exact products; publish negative |
| P1 compressor claim (DONE, FAIL) | frame <= xz -9e | high | ship as an audit codec, not compression |
| T13 repo 512 (DONE, FAIL) | >=0.60 copy at <=2.0 on the repo holdout | high | complete policy stays; 1,024 is the lever |
| T12b 1,024 (DONE, FAIL) | copy >0.620 at <=1.7334 | high | keep 512; more copy costs 0.272 bpb |
| north star memory half (DONE) | one cortex codes; 100% bytes attributed; 90 s pack fit | high | proven; `colib/RESULTS-NORTHSTAR.md` |
| north star generative half (DONE, PASS) | complete program of 32+ B with a statement | high | base 16/20, 3/20 statement; gen-fit 20/20 statement; free-running fails; `colib/RESULTS-COMPLETE.md` |
| quality parity | bpb parity at scale | — | **falsified** at 20M (code, text) |

- **Minimum success**: an exact pointer codec that matches the complete
  policy's copy (0.655) at <=2.0 B/decision.  The 512 codec is at
  0.620/1.7334 on the code corpus; one step away.
- **Strong success**: 0.70+ copy at <=2.0 on the repo holdout.
- The hard ceiling is the pack's parse coverage, not the top-4 recall
  (0.710 byte at 512).  The 1,024/2,048 packs are the capacity lever.
- The numbers are one seed, one run.  A product claim needs a second
  seed for T13 and a fixed holdout.

## 8. Artifacts

- `reports/POINTER-TOPK.md`: 256 pack, 0.722 top-4 byte.
- `reports/POINTER-TOPK-a512-s8000.md`: 512 pack, 0.617 coverage,
  0.710 top-4 byte, 0.438 exact top-4 bytes.
- `reports/POINTER-CODEC-a512.md`: T12 gate, 0.620 frame copy,
  1.7334 B/decision, exact round-trip.
- `runs/concept-pointer-code-a512-s8000/`: local model, lexicon, and
  metrics (gitignored).
- `reports/EVENT-LM.md`: retired event-fill path.
- `reports/TPACK-SCORE-CROSS.md`: RD1b cross-project miss.
- `reports/CONCEPT-POLICY.md`: complete policy, 0.655 / 2.63.
- `colib/RESULTS-TEXT.md`: E0 text control, 1.953 charged vs 1.827.
- `colib/RESULTS-CODE-20M.md`: E0 code scale, 1.673 vs 1.550.
- `reports/POINTER-REPO.md`: T13 repo holdout, 0.556 copy at 1.654
  B/decision (gate fail).
- `reports/POINTER-PACK1024.md`: T12b 1,024 pack, 0.721 copy but
  1.858 shared bpb (gate fail).
- `reports/CODEC-BASELINES.md`: the codec is 14.6% larger than xz
  -9e and 250x slower; it is not a compressor.
- `runs/concept-pointer-enwik8_10m-p20m-s6000/`,
  `runs/base-byte-10m-s0/`, `runs/base-byte-20m-s0/`,
  `runs/concept-pointer-code-p20m-s8000/`,
  `runs/concept-pointer-code-p20m-s6000/`,
  `runs/base-byte-code-p20m-s0/`: local models and metrics
  (gitignored).
