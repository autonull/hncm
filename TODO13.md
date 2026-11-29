# TODO13 — the concept policy, not the compressor

Status: 2026-11-29. T9a done (the restriction wins, the head does not); T5 done; T7 or stop next. Supersedes `TODO12.md` as the working plan.
`TODO12.md` is the record of T1-T10, the copy LM, the concept codec, and
the SFT/DPO pilot. `TODO11.md` and `TODO9.md` are the earlier records.

## 0. Fresh context: start here

- `108 passed`; the concept codec and the copy-pointer diagnostic are the
  head of this change.
- Run `cd cml && uv run pytest tests` before touching anything.
- Read, in order: `cml/reports/LEDGER.md`, `CONCEPT-CODEC.md`,
  `CONCEPT-POLICY.md`, `CONCEPT-UNION.md`, `EVENT-LM.md`,
  `TEMPLATES.md`, `COMPOSITION.md`, `COPY-LM-JOINT.md`,
  `COPY-REPO.md`, and `hncm.r4/r6/r7.md` (the original designs).
- **The north star is exact next-byte prediction with external memory.**
  The model generates novel bytes; the memory proposes exact spans; every
  copy is verified; the trunk is the fallback.  The metric is exactness,
  recall, and bytes/decision, **not bpb**.
- **The compression work is the substrate, not the objective.**  The parse
  is the teacher; the MDL charge is the regularizer; the bitstream is the
  verifier.  Do not optimize bpb as the main goal.
- **T9a is done: the candidate restriction is the lever, not the head.**
  The memory holds **75.1%** of held-out fills; SFT selects **12.7%**.
  Restricting the SFT fill head to the exact same-kind candidates and
  verifying the top 4 gives **0.249** overall (**+0.127**) and **0.261**
  on new combinations, for 2 bits per pointed fill and no trunk change.
  The learned head adds only **+0.009** top-1 / **+0.042** top-4 on the
  reachable subset; its top-1 mode fails the +10 gate.
- **T5 is done.**  The MCP codec roundtrip, the patch breadth, RD1b (a
  miss at +0.091), and the update-resume test are recorded.
- **The way is the installed pack on raw bytes.**  The content-addressed
  pointer over a 256-unit pack selects **0.722** of span bytes top-4 and
  **0.852** top-8, exact (`POINTER-TOPK.md`).  The event-fill LM is
  retired as the north-star path: it never sees the raw bytes, and an
  installed 256-fill pack still gives 0.118 conditional.
- **The next task is T12: ship the 512 pack.**  The 512 pack holds
  **0.710** top-4 byte, **0.438** exact, **1.400 B/decision**; wire it
  into the codec/MCP.  1,024 is a paid option, not a sweep.  T7 is
  secondary.
- **DPO is not the next lever.**  It collapsed before; the learned head
  barely moves the ranking, so T9b is closed.

## 0b. The architecture

Four channels, one policy.

1. **Exact span pack** — arity-0 concepts (repo memory, `a02-256`/`a02-1024`).
2. **Template pack** — arity-n concepts: exact fixed bytes + typed holes
   (`templates.py`, `tpack.py`).
3. **Copy memory** — verified prior spans, local or external, with a
   learned gate (`copylm.py`).
4. **Byte trunk** — frozen `-q2048`; codes novel bytes; never retrained.

The complete policy is:

```
bytes -> template parse -> events (template id + typed fills)
       -> fixed bytes (free) | fill lexicon (1 decision)
       | memory pointer (1 pointer) | literal bytes (fallback)
```

The concept codec realizes that policy exactly.  The event model is the
learned version of the selection step.  SFT teaches the next event from
the exact parse; the fill pointer selects the exact prior fill; DPO, if
used, selects between exact alternatives, never against a wrong byte.

## 0c. Measured results

| artifact | result | note |
|---|---|---|
| repo memory, version holdout | **0.993 coverage / 0.997 combined** | `COPY-REPO.md` |
| repo memory, cross-file | **0.871 / 0.942** | `COPY-REPO.md` |
| cross-project (flask/httpx) | **0.835-0.892 / 0.925-0.957** | `COPY-REPO-CROSS.md` |
| concept union | **0.954** vs flat 0.877, **+0.077** | `CONCEPT-UNION.md` |
| unseen fill combinations | **0.445** of held-out bytes | `CONCEPT-UNION.md` |
| complete policy | **0.380 decisions/B, 2.63 B/decision** | `CONCEPT-POLICY.md` |
| concept codec | **0.690 B/B frame, 21.31 B/decision**, exact | `CONCEPT-CODEC.md` |
| event SFT | **0.127 fill, 0.056 new combinations**, 1.802 bits/B | `EVENT-LM.md` |
| copy-pointer ceiling | **0.751**; recent pointer **0.099**; SFT **0.127** | `EVENT-LM.md` |
| DPO aggressive | 0.129 -> **0.058**, 0.062 -> 0.009 | collapse |
| DPO conservative | 0.117 -> 0.117, 0.041 -> 0.042 | tie |
| fill pointer, same-kind top-4 verified | **0.249 / 0.261 new**, +0.127, 2 bits | `EVENT-LM.md` |
| learned fill pointer, top-1 | 0.146 (+0.024), below the +3 stop | `EVENT-LM.md` |
| learned fill pointer, top-4 | 0.271 (+0.150); head +0.042 over identity | `EVENT-LM.md` |
| cross-project install, fastapi -> flask | **+0.091 bpb** literal gain; gate 0.15 | `TPACK-SCORE-CROSS.md` |
| cross-project install, same repo split | **+0.163 bpb**; gate 0.15 pass | `TPACK-SCORE.md` |
| installed-pack pointer, raw bytes | **0.722 top-4 / 0.852 top-8 byte**, exact | `POINTER-TOPK.md` |
| installed pack 512, trained 8k | **0.710 top-4 byte**, coverage 0.617, exact **0.438**, 1.400 B/decision | `runs/concept-pointer-code-a512-s8000` |
| event-fill LM, full fill memory | 0.118 byte-weighted top-4 | representation failure |

The concept memory is complementary: it adds 7.7 points of exact bytes
over the flat copy.  It is representation, not reasoning.  The copy
pointer is the bridge from representation to selection.

## 1. Shipped — do not regress

| product | command | measured | tests |
|---|---|---|---|
| repo-memory | `cml repo` | 80 files, 9.84 MB -> 476 KB = **20.7x** | `test_repo_memory.py` |
| repo-delta | `cml repo-delta` | 100/100 pairs exact, 8.3x | `REPO-DELTA.md` |
| patch-guard | `cml patch` | exact apply or hard error | `test_tools.py` |
| CMLP portfolio | `cml cmlp` | min(struct, gzip) + 10 B | `test_portfolio.py` |
| copy-lm (repo) | `cml copy-lm --accuracy` | 0.993 / 0.871, 100% exact | `test_copylm.py` |
| concept union | `cml concept-union` | 0.954, +0.077 | `test_templates.py` |
| concept policy | `cml concept-policy` | 2.63 B/decision | `test_templates.py` |
| concept codec | `cml concept-codec` | 0.690 B/B frame, exact, tamper-refusal | `test_tpack.py` |
| event SFT | `cml event-lm` | 0.127 fill, 0.056 new combos | `test_eventlm.py` |
| event DPO | `cml event-lm --dpo` | aggressive collapse, conservative tie | `test_eventlm.py` |
| event fill pointer | `cml event-lm --pointer` | 0.249 top-4 verified, exact | `test_eventlm.py` |
| MCP concept roundtrip | `cml mcp --pack` | exact encode/decode/score; refusal | `test_mcp.py` |
| patch guard breadth | `cml patch` | empty/reordered/malformed/multi-file exact or refusal | `test_tools.py` |
| repo update resume | `cml repo --update` | byte-exact after a mid-write failure | `test_repo_memory.py` |

## 2. What the research established

- **Exactness is structural, not statistical.**  The pack, templates, and
  copy pointers realize exact bytes; the trunk codes only novel bytes.
- **The copy memory generalizes across projects.**  A fastapi/requests/
  pytest pack covers 0.835-0.892 of flask/httpx files at 100% precision.
- **The concept channel is complementary.**  It covers +0.077 of bytes the
  flat copy misses; 0.445 of held-out bytes are known templates with new
  fills.
- **The complete zero-training policy is 2.63 B/decision.**  Fixed 0.342,
  lexicon fills 0.283, memory fills 0.030, literals 0.345.  The literal
  fills are the SFT target; the memory pointer is small at this scale.
- **Selection is the gap; candidate restriction closes it.**  The
  same-kind in-window ceiling is 0.455; restricting the SFT fill head to
  those candidates and verifying the top 4 lifts exact fills from 0.127
  to **0.249** (+0.127) and new combinations from 0.036 to 0.261.  The
  learned head adds only +0.009 top-1 / +0.042 top-4 on the reachable
  subset, so the restriction, not the head, is the lever.
- **The installed pack is the selector; raw bytes are the context.**
  The content-addressed pointer over a 256-unit pack selects **0.722**
  of span bytes top-4 and **0.852** top-8, exact.  The event-fill LM's
  0.118 is a representation failure: an event stream drops the raw
  bytes, and an installed 256-fill pack still gives 0.118 conditional.
  Retire the event-fill LM as the north-star path.
- **The pack is the capacity lever.**  A trained 512-unit pack lifts
  exact span bytes from 0.326 to **0.438** and bytes/decision from
  1.478 to **1.400** (top-4 verified, literal misses).  A zero-shot 512
  install loses (0.256), so the pack must train; 1,024 is a paid option,
  not a sweep.
- **Cross-project template install misses the 0.15 gate.**  A fastapi
  source pack on flask scores **+0.091 bpb** literal gain (the same-repo
  split passes at +0.163).  Template coverage is 0.199 of flask test
  bytes, below the byte-copy coverage (0.835-0.892), so a repo-memory
  pack is the cross-project product, not the template pack.
- **DPO cannot create the capability.**  Aggressive DPO collapses the
  SFT policy; conservative DPO ties.  The pointer head adds only +0.009
  top-1 / +0.042 top-4, so T9b is closed; DPO would not move a ranking
  the identity head already supplies.
- **The template table does not pay below 178 MB.**  The codec is an exact
  product, not a ratio win on small files.
- **The compression claim is retired.**  The parse channel costs 0.4355
  bpb; the event codec is 1.3801 charged.  The generative stream is
  ~1.047 payload.  Neither is the product.

## 3. Plan (ordered)

0. **North star — the complete concept policy.**  Target: exact
   next-byte/fill selection with the repo memory as the source.  The
   product metric is exact fill accuracy on held-out
   `(template, slot, fill)` plus bytes/decision, not bpb.
1. **T9a — fill pointer. DONE: the head is negative, the restriction is
   positive.**  `--pointer` trains a bilinear head over same-kind
   candidates on a frozen trunk; the label is the latest exact prior
   occurrence.  Gate: learned top-1 **0.146 (+0.024)** -> FAIL and below
   the +3 stop.  The identity head with the same-kind restriction and
   top-4 verification scores **0.249 (+0.127)** overall and **0.261** on
   new combinations, at 2 bits per pointed fill, with 100% verification
   and no bpb change -> PASS.  The product is the restriction.
   - The learned head adds **+0.009** top-1 / **+0.042** top-4 on the
     reachable subset; it does not justify a training stage.
   - Artifacts: `cml event-lm --pointer`, `reports/EVENT-LM.md`,
     `reports/event-lm.json`; 114 tests pass.
2. **T9b — DPO. CLOSED.**  The plan allowed it only after a strong
   pointer; the head barely moves the ranking, and aggressive DPO
   collapsed before (0.129 -> 0.058).  Do not run it.
3. **T5 — product hardening. DONE, CPU.**
   - MCP codec: `concept_roundtrip` ships exact encode/decode/score over
     one indexed file, with refusal; `test_mcp.py` covers it.
   - **RD1b:** cross-project install measured: fastapi -> flask
     **+0.091 bpb**, a miss of the 0.15 gate (`TPACK-SCORE-CROSS.md`).
     The same-repo split passes at +0.163 (`TPACK-SCORE.md`).  Do not
     rerun; the limit is template coverage (0.199 of flask test bytes).
   - patch-guard breadth: empty, reordered, malformed, and multi-file
     diffs apply exactly or refuse; `test_tools.py` covers all four.
   - repo memory/delta: `test_repo_update_resumes_after_failure` simulates
     a mid-update write failure and the rerun is byte-exact; the existing
     checkpoint/update tests cover the rest (`test_repo_memory.py`).
   - the same-kind top-4 event pointer is an event-fill policy, not a
     byte-codec fill pointer.  Keep it in `event-lm` until a score tool
     exists; do not duplicate it inside `fillcopy`.
4. **T11 — pointer codec as the policy. DONE.**
   - 256 pack: **0.722** top-4 byte, exact **0.326**, 1.478 B/decision.
   - 512 pack (8k steps): **0.710** top-4 byte, coverage 0.617, exact
     **0.438**, **1.400 B/decision** (top-4 + literal misses).  A
     zero-shot 512 install loses (0.256), so the pack must train.
   - The fixed top-4 index is a capability at 256; at 512 it also wins
     B/decision (1.400 vs 1.478).
5. **T12 — ship the 512 pack. NEXT, CPU.**  Wire the 512 pack + top-4
   verified mode into the codec/MCP; keep exactness.  1,024 is a paid
   option, not a sweep.
6. **T7 — 1-step copy gate. SECONDARY.**  The `COPY-LM-JOINT` gate is
   0.386 coverage at 100% precision and 1.56x.  It cuts checks; it does
   not move the selection.  Run only after T12.
7. **T8/T10 — done.**  The arity-n concept memory and the complete
   policy budget are recorded; do not rerun.
8. **RD1b — cross-project install. DONE, miss.**  A fastapi source pack
   on flask gives **+0.091 bpb** literal gain against the 0.15 gate
   (`TPACK-SCORE-CROSS.md`); the same-repo split passes at +0.163
   (`TPACK-SCORE.md`).  Template coverage (0.199) is the limit; do not
   rerun.

## 4. Queue

| id | hypothesis | command | pass signal | cost |
|---|---|---|---|---|
| ~~T9a~~ | fill pointer | `cml event-lm --pointer` | 0.249 top-4, +0.127; head +0.009 | done |
| ~~T9b~~ | DPO on exact pairs | `cml event-lm --dpo` | closed; DPO collapses, head adds little | closed |
| ~~T5~~ | product hardening | `cml mcp` codec, `cml patch` | MCP + patch + resume done; RD1b miss +0.091 | done |
| ~~T11~~ | pointer codec price | `cml pointer-topk`, 512 run | 256: 0.722 / 0.326 / 1.478; 512: 0.710 / 0.438 / 1.400 | done |
| **T12** | ship the 512 pack | codec/MCP with 512 + top-4 | exact; 0.438 exact bytes, 1.400 B/decision | CPU |
| **T7** | 1-step copy gate | copy head on the repo memory | secondary; cuts checks, not selection | paid |
| ~~RD1b~~ | cross-project install | `cml tpack --score --pack a --repo b` | done; fastapi -> flask +0.091, miss 0.15 | done |
| ~~T8~~ | arity-n concept memory | `cml concept-union` | 0.954; +0.077 | done |
| ~~T10~~ | complete policy | `cml concept-policy` | 2.63 B/decision | done |
| ~~T6~~ | repo-grounded copy | `cml copy-lm --accuracy` | 0.993 / 0.871 | done |
| ~~T6b~~ | cross-project copy | flask/httpx held-out | 0.835-0.892 | done |
| ~~T3i~~ | compression size claim | `CMLZ.md` gap table | retired; floor 1.0880 | done |
| ~~T3c~~ | factorized event head | `--factor` | lost 1.2% | closed |

## 5. What not to do

- **No DPO.**  Aggressive DPO collapses; the learned head barely moves
  the ranking, so T9b is closed.
- **No learned head on top of the restriction.**  It buys +0.009 top-1 /
  +0.042 top-4 on the reachable subset; the restriction buys +0.127.
- **No untrained pack install.**  A zero-shot 512 pack gives 0.256 exact
  bytes; the trained 512 gives 0.438.  Install only a trained pack.
- **No event-fill softmax as the north-star path.**  The event stream
  drops the raw bytes; an installed 256-fill pack still gives 0.118
  byte-weighted top-4.  The installed raw-byte pointer gives 0.722.
- **No top-1 framing for the pointer product.**  The policy is top-k
  verified; the learned top-1 arm is the negative.
- **No copy-vs-wrong pairs.**  Use hard pairs where both candidates are
  exact; "copy vs wrong byte" is trivial.
- **No bpb as the main goal.**  The product is exactness/recall and
  bytes/decision; bpb is a side metric.
- **No table claim without the charge.**  The template pack breaks even
  only at 178 MB; below it, the codec is a capability, not a ratio.
- **No training without a gate.**  T0 CPU default; T1 <=2 min GPU
  inference; T2 <=5 min by exception; no 20k/48 MB runs or sweeps.
- **No representation claim as reasoning.**  The concept union and the
  codec are representation; the pointer and the reasoning gate are the
  policy.
- **No event-only stream and no uncharged parse.**  Literal bytes are
  context after the trunk; the parse channel is charged.
- **No batched forward for an autoregressive stream.**  Step with the
  decoder's prefix or the decode desynchronizes.
- **Do not rename the factorized heads back to `type`/`span`/`byte`.**

## 6. Commands

```bash
cd cml
uv run pytest tests

# --- concept codec: exact, tamper-evident ---
uv run cml concept-codec fit --repo /home/me/hncm/cml --out /tmp/cml.tpack
uv run cml concept-codec encode --pack /tmp/cml.tpack \
  --memory /home/me/hncm/cml --in FILE --out FILE.cmlc
uv run cml concept-codec decode --pack /tmp/cml.tpack \
  --memory /home/me/hncm/cml --in FILE.cmlc --out FILE
uv run cml concept-codec score --pack /tmp/cml.tpack \
  --memory /home/me/hncm/cml --in FILE

# --- concept memory and policy ---
uv run cml concept-union --repo /home/me/hncm/cml --every 5
uv run cml concept-policy --repo /home/me/hncm/cml --every 5

# --- event SFT, pointer, and DPO ---
uv run cml event-lm --train-bytes 2000000 --test-bytes 100000 \
  --steps 300 --batch 32 --seq 128 --d 192 --layers 4 --heads 4
uv run cml event-lm --train-bytes 2000000 --test-bytes 100000 \
  --steps 300 --batch 32 --seq 128 --d 192 --layers 4 --heads 4 \
  --dpo --dpo-steps 20 --dpo-lr 1e-6 --beta 0.02
uv run cml event-lm --train-bytes 2000000 --test-bytes 100000 \
  --steps 300 --batch 32 --seq 128 --d 192 --layers 4 --heads 4 \
  --pointer

# --- repo-grounded copy ---
R=/home/me/.cache/hncm/edit/repos
uv run cml copy-lm --accuracy \
  --pack-history "$R/tiangolo__fastapi.git:fastapi/routing.py;$R/tiangolo__fastapi.git:fastapi/dependencies/utils.py;$R/psf__requests.git:requests/models.py;$R/pytest-dev__pytest.git:src/_pytest/fixtures.py;$R/pytest-dev__pytest.git:src/_pytest/python.py" \
  --holdout "$R/tiangolo__fastapi.git:fastapi/routing.py" --holdout-mode both

# --- smoke after every code change ---
uv run cml literal-lm --events-only --event-context \
  --pack runs/a02-256/artifacts/pack.bin \
  --d 64 --layers 1 --heads 4 --steps 10 --batch 4 --seq 64 \
  --train-bytes 200000 --test-bytes 100000 --tag=arch-smoke
```

Artifacts: `runs/a02-256/`, `runs/a02-1024/`, `runs/struct-arch-p256/`,
`runs/struct-lm-pack-1024-d512-48m-rope-drop20k/`,
`runs/codec-byte-model-code-756752-d448-l8-q2048/`.  The concept pack is
rebuilt from the repo; it is an installable artifact, not a committed run.

## References

- `cml/reports/LEDGER.md`: charged products and the north-star rows.
- `cml/reports/CONCEPT-CODEC.md`: the exact codec product.
- `cml/reports/CONCEPT-POLICY.md`: the complete policy budget.
- `cml/reports/CONCEPT-UNION.md`: arity-0 vs arity-n coverage.
- `cml/reports/EVENT-LM.md`: SFT, DPO, and the copy-pointer ceiling.
- `cml/reports/TEMPLATES.md`: template-fill headroom and the T1 gate.
- `cml/reports/COMPOSITION.md`: typed holes and unseen compositions.
- `cml/reports/COPY-LM-JOINT.md`: the verified copy gate.
- `cml/reports/COPY-REPO.md`, `COPY-REPO-CROSS.md`: repo copy coverage.
- `cml/reports/CMLZ.md`: the bitstream and the parse charge.
- `TODO12.md`: T1-T10 record; `TODO11.md`: data-scale record.
- `hncm.r4.md`, `hncm.r6.md`, `hncm.r7.md`: the original concept designs.
