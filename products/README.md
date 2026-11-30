# Products

Each product is self-contained: its own README explains what it is, how to
run it, what it costs, and what it does not do. Products share utilities
under `cml/` (the codec, the trunk and the CLI) but not documentation.
The CoLib pointer products additionally need a trained run; the numbers in
their READMEs come from the local artifacts named in `colib/*.md`.

**Start here:** [`EVALUATION.md`](EVALUATION.md) — the fair-comparison
rules and the whole 17-product matrix. The ledger is
[`PRODUCTS.md`](PRODUCTS.md); the decision is [`HARVEST.md`](HARVEST.md).
Each sheet ends with an `Evaluate` block: unit, acceptance, baseline,
cost, fair read, evidence.

| product | directory | one line |
|---|---|---|
| codec | [`codec/`](codec/README.md) | lossless byte codec for code, 6.3x exact, 9.4x frontier |
| delta | [`delta/`](delta/README.md) | exact version compression, 56.6x on hunk edits, CPU-only |
| memory | [`memory/`](memory/README.md) | exact history compression, 40x over 1,823 real versions, CPU-only |
| repo-memory | [`repo-memory/`](repo-memory/README.md) | exact searchable repo index, 20.7x on 80 files, `path:line` hits |
| memory-mcp | [`memory-mcp/`](memory-mcp/README.md) | MCP server: repo search, read, versions, diff |
| patch-guard | [`patch-guard/`](patch-guard/README.md) | apply a diff, refuse unless byte-exact |
| repo-delta | [`repo-delta/`](repo-delta/README.md) | exact delta between two commits, 85.8x on `README.md` |
| log-delta | [`log-delta/`](log-delta/README.md) | exact CI log history, 27.3x, 1.8x better than gzip |
| pack-doctor | [`pack-doctor/`](pack-doctor/README.md) | rank spans by net bits at the measured bpb |
| copy-lm | [`copy-lm/`](copy-lm/README.md) | byte LM with an exact copy head (research prototype) |
| template-pack | [`template-pack/`](template-pack/README.md) | exact templates, fills, provenance, search; audit, not compression |

### CoLib pointer products

The research line's shipped surfaces. They need a local run
(`runs/` is gitignored); the recipes are in `TODO14.md` §5. The full
ledger is [`PRODUCTS.md`](PRODUCTS.md); the analysis is
[`HARVEST.md`](HARVEST.md).

| product | directory | one line |
|---|---|---|
| pointer-codec | [`pointer-codec/`](pointer-codec/README.md) | exact span codec over an installed pack; audit, not compression |
| pointer-provenance | [`pointer-provenance/`](pointer-provenance/README.md) | every emitted byte `copy@offset` or `~neural` |
| pointer-complete | [`pointer-complete/`](pointer-complete/README.md) | sound completion; 20/20 statements after a 102 s fit |
| pointer-adapt | [`pointer-adapt/`](pointer-adapt/README.md) | 34 s domain fit, target −21% payload bpb |
| pointer-novelty | [`pointer-novelty/`](pointer-novelty/README.md) | exact payload cost, 4.11 vs 1.59–1.81 OOD |
| pointer-pack | [`pointer-pack/`](pointer-pack/README.md) | pack edits as data; retired ids never parse |

## Not productized

| surface | why not |
|---|---|
| P0 technique (equal-quality LM) | falsified at 20M on code and text; no product claim |
| P5 fast decoder | 11,000x slower than zstd; no speed product |
| P7 arity-n holes | gated by E1; no product without semantic generation |
| P9 benchmark + paper | a publication, not a shipped surface; the ledger is in `PRODUCTS.md` |
