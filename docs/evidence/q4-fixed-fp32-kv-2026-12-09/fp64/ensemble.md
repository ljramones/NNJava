| p·V order (float32 elsewhere) | vs FP64: max abs | RMS | strict-gate violations |
|---|---:|---:|---:|
| BLAS matmul (Accelerate) | 0.033003 | 0.0064777 | 0 |
| sequential | 0.041977 | 0.0083116 | 90 |
| sequential, reversed | 0.030510 | 0.0061187 | 0 |
| blocks of 32 | 0.037639 | 0.0076366 | 61 |
| blocks of 128 | 0.044225 | 0.0077187 | 841 |
| pairwise tree | 0.046557 | 0.0089205 | 1002 |
| FP64 accumulation, rounded to FP32 | 0.038135 | 0.0072202 | 80 |
