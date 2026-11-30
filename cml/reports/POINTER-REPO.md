# Pointer on the repo holdout (T13)

- split: 761,437 B train / 97,295 B held-out, every 5th `.py` under `cml/`
- pack 512 units / 5,922 B; d256 l6, 8,000 steps, n-gram joint, seed 0
- parse coverage **0.556**; **1.654 B/decision** (58,808 decisions, 54,120 span bytes)
- frame 2.558 payload / 3.049 shared bpb; 97,295 B exact round-trip
- gate: copy >=0.60 at <=2.0 B/decision: FAIL

Complete policy on the same split: 0.655 copy at 2.63 B/decision.
A pass means the pointer beats the complete policy's budget with a
fitted repo pack; it does not install the code pack.

Run: `pointer-repo-a512-s8000` (local, gitignored).
