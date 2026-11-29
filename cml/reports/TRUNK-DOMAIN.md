# Trunk context and domain

- frozen `codec-byte-model-code-756752-d448-l8-q2048`, 16,384 B per slice
- no training; one forward per 2,048-byte chunk (or the named chunk)

## Chunk size (code)

| chunk | bpb | seconds |
|---:|---:|---:|
| 256 | 1.5376 | 0.4 |
| 512 | 1.3995 | 0.2 |
| 1024 | 1.2971 | 0.1 |
| 2048 | 1.2377 | 0.1 |

## Domain (2,048-byte chunks)

| corpus | bpb | seconds |
|---|---:|---:|
| code | 1.2377 | 0.1 |
| shakespeare | 3.2243 | 0.1 |
| json | 2.8351 | 0.1 |
| toml | 2.8085 | 0.1 |
| log | 2.5357 | 0.0 |

## Read

- The trunk is a code model.  A prose or config slice that costs much more
  is off-domain; do not quote the code number as a general codec.
- A smaller chunk loses context.  If 512 is close to 2,048, the product
  can offer random access at a small bpb premium.
