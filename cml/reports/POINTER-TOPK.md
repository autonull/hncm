# Pointer top-k: exact unit selection over the installed pack

- run `concept-pointer-code-p5m-s8000`: 256 installed units, 97,608 span targets, 341,444 span bytes
- held-out test: 756,752 B; coverage 0.451; exact top-4 bytes 0.326

| k | top-k unweighted | top-k byte-weighted |
|---:|---:|---:|
| 1 | 0.627 | 0.485 |
| 4 | 0.842 | 0.722 |
| 8 | 0.923 | 0.852 |

The encoder verifies the exact unit; top-k is the proposal recall, not the codec exactness.
