# Concept codec: exact templates, fills, and memory

- pack `/tmp/cml.tpack`: 3,630 templates; memory 955,781 B
- file `/tmp/params.py`: 29,896 B; blob 20,401 B (0.682 B/B)
- fixed 0.190, fill 0.315, literal 0.495
- fill pointers: local 0.271, pack 0.005, literal 0.039
- 0.047 decisions/B; 21.31 B/decision
- round-trip OK; table 125,049 B

## Read

- every fixed byte is a template emission; every fill is an exact local or memory pointer, or a literal run.
- the decoder replays the same table and memory; verification is a byte comparison, not a model call.
- the table is charged once (125,049 B); on a small file it dominates. This is an exact structural product, not a ratio win below the break-even.

Took 0.1 s CPU.
