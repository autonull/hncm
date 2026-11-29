# Pack selection: table charged, files held out

- corpus `code` sha `7ae9de7b4a15`; first 32 MB = 1,987 files
- holdout: every 7th file = 284 files / 4,442,845 B
- train: 1,703 files / 28,332,483 B
- event model d192 × 4 layers × 4 heads, seq 256, batch 32, 10,000 steps,
  seed 0, literal bytes as context
- metric: `charged = event + literal + 8*len(lex.blob())/n`; the table is
  charged once on the evaluated bytes

| spans | coverage | event bpb | literal bpb | table bpb | charged bpb | val trunk | gain | exact lines |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.269 | 0.0428 | 0.7329 | 0.0027 | 0.7785 | 0.7833 | +0.0048 | 0.010 |
| **256** | **0.422** | **0.1121** | **0.6460** | **0.0052** | **0.7633** | 0.7833 | **+0.0200** | 0.017 |
| 512 | 0.565 | 0.2401 | 0.5453 | 0.0100 | 0.7954 | 0.7833 | -0.0121 | 0.057 |
| 1,024 | 0.668 | 0.3824 | 0.4548 | 0.0205 | 0.8577 | 0.7833 | -0.0744 | 0.070 |

## Read

- **256 spans wins on held-out files**: 0.7633 charged, ahead of 128
  (0.7785), 512 (0.7954), and 1,024 (0.8577).
- The 1,024-span pack misses even the +0.03 gate on validation: its table
  charge (0.0205) and event cost (0.3824) outweigh the literal gain.
  The earlier test-set bracket gave the same ranking.
- Test confirmation, once, with the same code and the 256-span pack on
  756,752 B: charged **0.9446** vs trunk **0.9739** (+0.0293), round-trip
  **OK**, exact lines **0.056**. See `LITERAL-LMconfirm-p256.md`.
- **These charges exclude the parse channel.** With the segmentation
  carried, the ranking inverts: 128 spans is the cheapest real stream
  (1.0880 ideal-parse floor) and the 256-span advantage disappears. See
  `CMLZ.md` §T3i. The ranking above is a model-cost ranking, not a codec
  ranking.
- The test slice is harder than validation (trunk 0.974 vs 0.783), so the
  test number is the conservative one. The ranking transfers.
- Exact lines remain ~1-6%; the 15% clause needs the template/fill layer
  (T3g), not a larger span pack.
