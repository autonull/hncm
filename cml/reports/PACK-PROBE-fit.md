# Pack probe: installed pack on held-out code

- pack `/tmp/a02-fit.bin`: 498 spans, 7,413 B
- run `codec-byte-model-code-756752-d448-l8` on `code` sha `7ae9de7b4a15`, held-out 756,752 B
- trunk stream-only 1.265 bpb; copy reference 0.974 bpb
- pack ids are free; pack bytes are charged once per file

| coverage | payload bpb | pack bpb | total bpb | net vs trunk | delta vs copy | calls/B | speedup | round-trip | gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.142 | 1.220 | 0.078 | 1.298 | -0.033 | +0.324 | 0.858 | 1.16x | OK | fail |

## Read

- total 1.298 bpb: 1.220 literal + 0.078 pack.
- net vs the trunk without a pack: -0.033 bpb; delta vs the copy arm: +0.324 bpb.
- parse round-trip OK; every emitted byte is a pack span or a neural literal.

Took 13.1 s on one GPU.
