# Pointer top-k: exact unit selection over the installed pack

- run `concept-pointer-code-a512-s8000`: 512 installed units, 148,357 span targets, 467,145 span bytes
- held-out test: 756,752 B; coverage 0.617; exact top-4 bytes 0.438

| k | top-k unweighted | top-k byte-weighted |
|---:|---:|---:|
| 1 | 0.600 | 0.495 |
| 4 | 0.792 | 0.710 |
| 8 | 0.869 | 0.813 |

The encoder verifies the exact unit; top-k is the proposal recall, not the codec exactness.
