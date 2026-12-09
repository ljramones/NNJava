| KV mode | p·V order | vs FP64 max | RMS | violations | vs FP32 oracle max | RMS | violations | greedy IDs equal |
|---|---|---:|---:|---:|---:|---:|---:|---|
| fixed | BLAS matmul (Accelerate) | 0.033003 | 0.0064777 | 0 | 0.043414 | 0.0084034 | 999 | True |
| fixed | sequential | 0.041977 | 0.0083116 | 90 | 0.033162 | 0.0069632 | 2 | True |
| fixed | sequential, reversed | 0.030510 | 0.0061187 | 0 | 0.030113 | 0.0058442 | 0 | True |
| fixed | blocks of 32 | 0.037639 | 0.0076366 | 61 | 0.035271 | 0.0076689 | 3 | True |
| fixed | blocks of 128 | 0.044225 | 0.0077187 | 841 | 0.042126 | 0.0071225 | 14 | True |
| fixed | pairwise tree | 0.046557 | 0.0089205 | 1002 | 0.036027 | 0.0070392 | 2 | True |
| fixed | FP64 accumulation, rounded to FP32 | 0.038135 | 0.0072202 | 80 | 0.034432 | 0.0069258 | 1 | True |
| paged | BLAS matmul (Accelerate) | 0.036079 | 0.0082985 | 6 | 0.041441 | 0.0094661 | 92 | True |
| paged | sequential | 0.041601 | 0.0079222 | 101 | 0.039706 | 0.0082829 | 28 | True |
| paged | sequential, reversed | 0.040269 | 0.0090687 | 62 | 0.039017 | 0.0088532 | 39 | True |
| paged | blocks of 32 | 0.039666 | 0.0084062 | 11 | 0.045413 | 0.0087694 | 254 | True |
| paged | blocks of 128 | 0.036478 | 0.0087475 | 27 | 0.038215 | 0.0088405 | 33 | True |
| paged | pairwise tree | 0.042208 | 0.0082280 | 141 | 0.034084 | 0.0066850 | 0 | True |
| paged | FP64 accumulation, rounded to FP32 | 0.044675 | 0.0087935 | 1242 | 0.037220 | 0.0079418 | 26 | True |
