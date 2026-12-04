# TODO16 — the pack portfolio: diversify, combine, decide

Status: 2026-12-04. **Fresh session: read `HANDOFF-STRUCTLM.md`
first.** Supersedes the single route in `TODO15.md` §11. The
North Star is unchanged (`colib/README.md`): a 1B byte-native LM that
matches BPE on text and beats it on code at equal compute, with exact
spans and a short install. What changes is the **portfolio**: six
combinable bets, each with its own gate and kill rule, instead of one
1B bet. Combine only the winners.

## 0. What TODO15 established (the base)

- **A** (5M / 32 MB code, 2 seeds): 1.2643 vs 1.3273, charged **−0.0615**.
- **B** (20M / 90 MB text; 32 MB code, 2 seeds): **−0.0949 / −0.0531**, exact.
- **C curve** (1 seed, text): −0.0949 → −0.0704 → −0.0571 at 98 / 250 / 500M tokens; the gap **erodes**.
- **Pack size** (2 seeds, text): 256 `1.4732/1.4661`; 1,024 `1.4542/1.4542`, charged `−0.1123/−0.1033` (mean **−0.1078**); 4,096 `1.4542` (1 seed, equal; charged `−0.1063`, worse). The lever is real and **saturates at 1,024**; the seed spread is under 0.001.
- **Cross-domain**: text pack wins text by `+0.0509` at matched 32 MB; code is generic (`+0.0033`).
- **Nested**: the 256 pack is exactly the first 256 entries of the 1,024 pack; sizes are a prefix chain.
- **Install**: 5k passes, 1k fails; the 20M selector is unrun.
- **BPE baseline** (A3): missing.

## 1. The diagnosis

The pack is a **low-data vocabulary win**; the scale route is unproven;
the artifact (install, deletion, routing, exactness) is real. One 1B bet
risks everything on the C curve, which is negative so far. Diversify:
six bets, each cheap, each combinable.

## 1b. The success tiers (usable → remarkable → breakthrough)

| tier | requirements | status |
|---|---|---|
| **usable** | 1,024 pack, exact, 20M / 90 MB, charged ≤ byte −0.03; install 5k | **works, 2 seeds** |
| **remarkable** | 2 seeds at 1,024; a router ≥0.005 *or* BPE ≥0.01 text / ≥0.03 code; install 5k; deletion | **2-seed 1,024 done**; router/BPE next |
| **breakthrough** | 1,024 holds at 500M; 1B / 8×A100 matches BPE text, beats code | gated |

**Remarkable in some form** = any one of: a 2-seed 1,024 win; a router
that beats the best single; a BPE win at 20M; a deletion certificate.
If BPE fails, the 2-seed 1,024 + router + exact install is still
remarkable; if the router fails, the 2-seed 1,024 + BPE is; if both fail,
the 1,024 + install is usable. The portfolio guarantees a result at some
tier, not at the top tier.

## 2. The portfolio

| bet | question | gate | cost | combines with |
|---|---|---|---|---|
| **P** size ladder | does more spans keep paying? | **closed:** 1,024 → 4,096 is `0.0000` payload, `+0.0060` charged; 16,384 is not worth it; 1,024 stands | ~8 min | R, S |
| **R** router | does routing beat the best single? | ≥0.005 at 20M / 90 MB | ~3 min, zero training | P, T |
| **T** temporal | does a decayed pack delete / migrate? | removed domain ±0.02; others ±0.005; exact | ~10 min | R, F |
| **F** closed-form | does a ridge install recover ≥50% of the 5k gain? | ≥50%, exact | CPU minutes | T, P |
| **B** BPE | does the pack beat a matched BPE? | ≥0.01 text, ≥0.03 code at 20M / 90 MB | ~1 h | P, S |
| **S** scale | does 4,096 hold at 500M; then 1B? | no erosion at 500M; then BPE parity | ~68 min; then ~5.5 days on 8×A100 | P, R, B |

### 2b. Absorbed from Computronium (2026-12-04)

| technique | disposition |
|---|---|
| **plasticity axis** (writable ψ on frozen θ) | **absorbed**: `freeze_trunk` |
| **RoutingPlasticity** | **absorbed** as R (the router) |
| **TemporalPsiPlasticity** (decay/forget) | **absorbed** as T (deletion/migration) |
| **ClosedFormRidgePlasticity** | **absorbed** as F (closed-form install) |
| **Zero-Extension** (`NullPlasticity`) | **absorbed** as a sanity test: 0 spans = byte-only |
| **identity cards** | **absorbed**: `products/struct-lm/IDENTITY.md` |
| **resource vector** | **absorbed**: ψ / θ / pack sizes |
| PEPITA / LEMMA credit | **rejected**: backprop is not the bottleneck on one GPU |
| EnergyMinimization / Thermodynamic | **rejected**: a feedforward LM, not equilibrium |
| SubstrateCoupled / RuleState | **rejected**: digital GPU, no symbolic rules |
| six-axis `SystemTrainer` | **not used**: the pack is the P-axis only |
| experiment kernel / registry locks | **not used**: one repo, not a 96-spec registry |
| task suite (`tiny_shakespeare`, `wikitext2`) | **candidate**: a second corpus for generality, ~5 min |

The six-axis framing is the useful part: our pack is a **P-axis swap**
on a fixed geometry, dynamics, credit, and update. The identity cards
are the cheap, zero-GPU artifact that makes the primitives auditable.

## 3. The combination: the routed nested plastic pack

```
1,024 nested spans ──► route per context ──► decay old rows ──► exact spans
        │                      │                    │
   P (size, closed)       R (route)            T (delete)
        └───────────── F (closed-form install) ─────┘
```

Each bet adds one property to the artifact: size, routing, deletion,
cheap install. Combine only the winners; a failed bet drops its property,
not the artifact.

## 4. Order and decision

1. **P: closed.** 4,096 is `1.4542` (equal to 1,024) and charged worse
   (`+0.0060`); the ladder saturates at 1,024. No 16,384.
1b. **Second seed at 1,024** (~7 min, running): makes the lever a 2-seed
   headline; the byte control is B0 seed 1 (`1.5595`).
2. **R**: route 256 / 1,024 on 20M / 90 MB (~3 min). Beats the best
   single → keep the router; else single pack.
3. **B**: a matched BPE at 20M / 90 MB (~1 h). The pack beats it on text
   and code → the route lives; BPE wins → the North Star is not reachable
   by this route; publish A+B.
4. **T / F**: decay + closed-form (~10 min). The deletion/install
   artifact; independent of the quality gate.
5. **S**: 1,024 at 500M tokens (~68 min). Holds → the 1B on 8×A100
   (~5.5 days); erodes → no 1B.

Stop at any failed gate; publish the winners and the negatives. Do not
run S before P, R, and B.

## 5. Kill rules

- P saturates → drop the size ladder; 256 / 1,024 stand.
- R loses → single pack; no ensemble.
- B wins → the North Star is not reachable by this route; the paper is A+B.
- T fails → no deletion; the artifact is install-only.
- F fails → the 5k fit stands; no closed form.
- S erodes → no 1B; the paper is A+B.
- Any exactness mismatch → fix before continuing.
- Any single seed → not a headline.
- Any table charge reported only on the test → invalid.

## 6. Costs

| bet | GPU min | CPU min | artifact bytes |
|---|---:|---:|---:|
| P 4,096 | ~8 | ~24 | 89,683 B |
| P 16,384 | ~8 | ~24 | ~350 KB |
| R | ~3 | — | 0 |
| T | ~10 | — | pack-sized |
| F | — | ~10 | 0 |
| B BPE | ~60 | ~10 | tokenizer-sized |
| S 500M | ~68 | — | pack-sized |
| S 1B (8×A100) | ~5.5 days | — | pack-sized |

One GPU job at a time; CPU induction overlaps GPU training; the
per-length cache and the nested evaluation keep the sweeps affordable.

## 6b. The screen protocol (resourceful)

A screen ranks candidates; it is not a headline. The cheapest valid
screen is 1 seed, the A scale, 3000 steps, a fixed 1 MB eval slice, and
a 9 MB pack sample. A candidate is promoted when it beats the incumbent
by ≥2× the known seed noise (≥0.005).

| stage | scale | seeds | steps | eval | pack | cost |
|---|---|---:|---:|---|---:|---:|
| screen | 5M / 32 MB | 1 | 3000 | 1 MB fixed | 9 MB | ~3 min |
| confirm | 20M / 90 MB | 2 | 6000 | 10 MB | 90 MB | ~28 min |
| curve | 20M / 500M tok | 1 | 15259 | 10 MB | 90 MB | ~34 min |
| scale | 20M / 1B tok | 1 | 61035 | 10 MB | 90 MB | ~2.3 h |

What cannot be shortened without changing the result:

- the headline comparison: 2 seeds, the full rung, the full test;
- the BPE baseline: a weak BPE overstates the pack win;
- the exactness round-trip: cheap, always full;
- the C 500M point: a shorter run is a different curve point;
- the 1B: 8×A100; a screen cannot replace it.

A screen that is not promoted is still evidence of ranking, not of the
headline. The 1,024 2-seed result is a **confirm**, not a screen.

## 7. What this does not change

The claim ladder is unchanged: A and B pass, C erodes, D/E need 8×A100.
The portfolio does not make the 1B cheap; it makes the **decision** cheap:
each bet can kill itself before the 5.5-day spend.

## 8. Evidence

- `TODO15.md` — the A+B record, the C curve, the cross-domain control.
- `cml/reports/STRUCT-LMp1024-text-s0.md` — the size lever at 1,024.
- `cml/reports/STRUCT-LMp4096-text-s0.md` — the 4,096 result (running).
- `cml/reports/STRUCT-LMc1-text-500m-s0.md` — the C curve.
- `cml/reports/STRUCT-LMx-text32-on-text-s0.md` — the pack swap.
- `cml/structlm.py` — `freeze_trunk`, `nested`, `pack_embedding`.
- `cml/cml.py` — `_length_candidates`, `_candidates`.

## 9. Next action

P is closed at 1,024; the router (256 / 1,024) is next (~3 min). B
(BPE) is the next real spend; it is the only test that compares against
the North Star's actual baseline. S uses the 1,024 pack at 500M tokens.

One sentence: **diversify or die: the size ladder, the router, the
plastic install, the BPE control, and the scale test; combine only the
winners, and let each gate kill its own bet.**
