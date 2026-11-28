# Pack probe: installed pack on held-out code

- pack `/tmp/fit-i0-u256.bin`: 256 spans, 2,553 B
- run `codec-byte-model-code-756752-d448-l8` on `code` sha `7ae9de7b4a15`, held-out 756,752 B
- trunk stream-only 1.265 bpb; copy reference 0.974 bpb
- pack ids are free; pack bytes are charged once per file

| coverage | payload bpb | pack bpb | total bpb | net vs trunk | delta vs copy | calls/B | speedup | round-trip | gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.567 | 0.857 | 0.027 | 0.884 | +0.381 | -0.090 | 0.433 | 2.31x | OK | pass |

## Read

- total 0.884 bpb: 0.857 literal + 0.027 pack.
- net vs the trunk without a pack: +0.381 bpb; delta vs the copy arm: -0.090 bpb.
- parse round-trip OK; every emitted byte is a pack span or a neural literal.

Took 12.5 s on one GPU.
