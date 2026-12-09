| Source | vs FP64: max abs | RMS | mean abs | strict-gate violations (0.03 + 0.003·|ref|) | vs FP32 CPU: max abs | RMS |
|---|---:|---:|---:|---:|---:|---:|
| FP32 CPU reference (Torch) | 0.048971 | 0.0078537 | 0.0055582 | 3754 | 0.000000 | 0.0000000 |
| GPU fixed FP32 KV, released (SKINNY p·V) | 0.061657 | 0.0094148 | 0.0065056 | 9895 | 0.042257 | 0.0078709 |
| GPU fixed FP32 KV, 1.14.1 rule (old order) | 0.047903 | 0.0081910 | 0.0057612 | 2671 | 0.033494 | 0.0072324 |
| GPU paged FP16 KV | 0.034142 | 0.0077757 | 0.0059009 | 9 | 0.039762 | 0.0083693 |
