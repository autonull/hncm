# Copy-or-generate LM: exact next-byte accuracy

- trunk `codec-byte-model-code-756752-d448-l8-q2048`; 2048 B window; 100,000 B held-out
- memory pack 2,000,000 B; longest prior match: min 8 B, cap 64 B, depth 16; no head, no training

| coverage | precision | mean span | copy top1 | fallback top1 | trunk exact | combined | benefit | recovery |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.784 | 1.000 | 12.4 | 0.833 | 0.578 | 0.778 | **0.909** | +0.131 | 0.589 |

## Read

- the copy covers 77,064/98,304 bytes = 0.784, all exact.
- the trunk is already right on 0.833 of the copied bytes; the copy adds +0.131 exact/byte.
- the combined error falls by 0.589 of the trunk's errors on the copied positions.
- this is a capability metric, not a code-length metric.
