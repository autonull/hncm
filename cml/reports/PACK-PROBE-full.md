# Pack probe: installed pack on held-out code

- pack `runs/a02-1024/artifacts/pack.bin`: 1,024 spans, 11,333 B
- run `codec-byte-model-code-756752-d448-l8` on `code` sha `7ae9de7b4a15`, held-out 756,752 B
- trunk stream-only 1.265 bpb; copy reference 0.974 bpb
- pack ids are free; pack bytes are charged once per file

| coverage | payload bpb | pack bpb | total bpb | net vs trunk | delta vs copy | calls/B | speedup | round-trip | gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.686 | 0.684 | 0.120 | 0.804 | +0.461 | -0.170 | 0.314 | 3.19x | OK | pass |

## Read

- total 0.804 bpb: 0.684 literal + 0.120 pack.
- net vs the trunk without a pack: +0.461 bpb; delta vs the copy arm: -0.170 bpb.
- parse round-trip OK; every emitted byte is a pack span or a neural literal.

Took 12.1 s on one GPU.
