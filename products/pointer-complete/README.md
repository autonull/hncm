# `pointer-complete` — sound completion of a program

Given a prompt, return the best program that **parses**, or refuse.
Every byte is tagged. A structural closer is priced by the model; the
program only ships when every byte re-parses.

```bash
uv run cml pointer-codec complete --run concept-pointer-code-a512-s8000 \
  --prompt 'def f(x):'
uv run cml pointer-gate --run concept-pointer-genstrip-a512-s3000 \
  --prompts 20
uv run cml pointer-genfit --steps 3000
```

MCP: `pointer_complete` (no repo index needed).

## Numbers

20 held-out headers, min 32 B: base **16/20 valid** (3/20 with a
statement); after a **102 s** docstring-free fit, **20/20 valid and
20/20 with a statement** (10/10 on a second set; hole prompts 9/10 new
statements). **0** tag mismatches; exact round-trip; gate 188 s.

## Cost

The fit pays **+0.43 codec bpb** on a 50 KB slice (2.24 vs 1.81). The
generator is sound, not semantically correct: statements parse but are
often nonsense.

## Not this product

- Free generation: diverges in ~2 events; do not sell it as a chatbot.
- JSON: untested.
- Typed holes: gated (E1).

Evidence: `colib/RESULTS-COMPLETE.md`.

## Evaluate
- **Unit:** valid 32+ B programs and statement-bearing bodies.
- **Acceptance:** every returned program re-parses; 0 tag mismatches; base 16/20, fit 20/20 (one seed).
- **Baseline:** free sample 0/32; no byte-LM compile-rate baseline measured.
- **Cost:** 10 s/program; 102 s fit; the fit pays +0.43 codec bpb.
- **Fair read:** sound, not semantically correct; one seed; gate 188 s.
- **Evidence:** `colib/RESULTS-COMPLETE.md`.
