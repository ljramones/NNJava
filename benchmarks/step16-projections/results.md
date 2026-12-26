# Step 16 · Single-token projections on the M4 Max

Complete down projection (Q4_K + Q6_K) passed the whole-response gate. Stock averaged 49.65 tok/s and the candidate 51.90 tok/s, saving 0.875 ms/token across the complete response. It won 8/8 fresh blocks.

The experiment measured NNJava on the Llama 3.1 8B Instruct Q4_K_M checkpoint, starting from an occupied 4,096-token cache and advancing the same 128 token IDs as Step 15. Each Java and native call returned all 128,256 FP32 logits. Every bench arm shared the existing model weights. All GPU work ran under the common exclusive benchmark lock.

## Public decode results

| Independent change | Stock tok/s | Candidate tok/s | llama.cpp tok/s | Saved ms/token | Wins / 8 | Gate |
|---|---:|---:|---:|---:|---:|---|
| Q square shuffle | 51.76 | 51.19 | 68.21 | -0.216 | 1 | Miss |
| O square shuffle with residual | 51.76 | 51.28 | 68.21 | -0.182 | 4 | Miss |
| Down Q4_K | 51.76 | 52.11 | 68.21 | +0.129 | 6 | Miss |
| Down Q6_K | 51.76 | 52.40 | 68.21 | +0.234 | 6 | Miss |
| Complete down projection (Q4_K + Q6_K) | 49.65 | 51.90 | 66.78 | +0.875 | 8 | Pass |

The individual arms share the same stock and native control in each block. Each arm ran a full warm response immediately before its timed repeat. Switching a Java route retained the same model and KV cache in that process. The second fresh process set reversed the order of the first set in each block. A route had to win at least seven of eight blocks and save time in both process sets. The independently paired means and run-order strata are below.

| Change | Saved in process set 1, ms | Saved in set 2, ms | Stock first, ms | Candidate first, ms |
|---|---:|---:|---:|---:|
| Q square shuffle | -0.323 | -0.110 | -0.293 | -0.140 |
| O square shuffle with residual | -0.302 | -0.061 | -0.147 | -0.217 |
| Down Q4_K | +0.037 | +0.222 | +0.191 | +0.068 |
| Down Q6_K | +0.080 | +0.388 | +0.252 | +0.217 |
| Complete down projection (Q4_K + Q6_K) | +0.778 | +0.972 | +0.824 | +0.925 |

## Isolated timings and implementation

| Projection | Outputs per SIMD group | Median GPU saving | Paired ms saved | Wins / 40 |
|---|---:|---:|---:|---:|
| Q square shuffle | Stock layout | 3.1% | 0.031 | 38 |
| O square shuffle with residual | Stock layout | 3.5% | 0.034 | 39 |
| Down Q4_K | 1 | 23.0% | 0.346 | 40 |
| Down Q4_K | 2 | 22.2% | 0.333 | 40 |
| Down Q4_K | 4 | 16.6% | 0.249 | 40 |
| Down Q6_K | 1 | 15.6% | 0.315 | 40 |
| Down Q6_K | 2 | 14.5% | 0.295 | 40 |
| Down Q6_K | 4 | 11.6% | 0.235 | 40 |

The screen used the captured input, residual and output tensors from position 4,160 and the original weights of all 32 layers. Each format-specific down timing spans its 16 layers. Each Q or O timing spans all 32. Each JVM ran 20 counterbalanced adjacent pairs per variant. Every variant passed screening in both JVMs. There were 1,280 bit-for-bit layer output checks at the warm and final checkpoints. The one-output variant won the width selection for both down formats.

The square experiment uses the original Step 7 fixed-order Metal shuffle and stock dispatch configuration. The historical 5.7% saving was paired caller time on a synthetic square fixture with residual addition, which matches O’s epilogue. Q writes plain FP16. Step 16 reports GPU time for the isolated real-layer comparison and caller time for the complete model.

Stock down already specializes by format and processes two outputs per SIMD group. The new versions fix the 14,336 × 4,096 shape, change the packed loads and workgroup geometry, reuse activation words, and retain the fixed-order accumulation and shuffle tree. The Q4_K and Q6_K variants read the existing planar weights. The two buffer bindings for weight access refer to the same allocation. All six compiled on native Metal. Six separately generated SPIR-V variants passed offline validation. Physical register spills were not measured. The performance comparison measures the combined implementation changes.

## Numerical checks and prefill

- Individual qualification reproduced 1,290 Java and 258 native full-vocabulary vector digests across both process sets. Each route contributed 129 positions per process, including the shared prefix endpoint. Actual dispatch counters verified Q and O on 32 layers and each down format on 16 whenever enabled.
- In the 512-token prefill control, stock averaged 732.4 ms and all route flags enabled for that phase averaged 696.9 ms. The output hashes agreed and all candidate dispatch counters stayed at zero. This short control checks routing and output. Its elapsed times are sensitive to run conditions.
- Down-family qualification reproduced 516 Java and 258 native full-vocabulary vector digests across both process sets. Each route contributed 129 positions per process, including the shared prefix endpoint. Actual dispatch counters verified Q and O on 32 layers and each down format on 16 whenever enabled.
- In the 512-token prefill control, stock averaged 787.7 ms and all route flags enabled for that phase averaged 785.4 ms. The output hashes agreed and all candidate dispatch counters stayed at zero. This short control checks routing and output. Its elapsed times are sensitive to run conditions.

## What the result supports

On the matched blocks for Complete down projection (Q4_K + Q6_K), the 90% reference target was 16.637 ms/token. Stock needed to save 3.504 ms/token. The candidate delivered 77.7% of that block’s native throughput. Step 15’s pooled confirmation target required 2.481 ms/token, illustrating why the native control belongs in each block.

The two one-output down variants saved about 0.346 and 0.315 ms in their respective isolated replays. The direct full-model test of both together measured +0.875 ms/token across 32 layers. It used the existing allocations for weights, activations, residuals and outputs. The screen verifies hardware execution and arithmetic, while the whole-model result establishes how much reached the caller. The two square roles missed their independent gates, so Q and O remain on the stock implementation for this checkpoint.

The complete-down comparison covers both formats together and uses adjacent Java arms in each block, alternating their order. The native control ran immediately before or after the Java pair. The separate per-format trials used a shared stock control across all four candidates. The family trial was specified after isolation and before the second individual process set completed. Each outcome applies to the exact route tested.

The reported results qualify this real-checkpoint Metal fixture. The adapters and kernels are preserved as local experimental sources. Production integration should retain the tested shape, format, epilogue and device constraints and the existing fallback.

The independent Q/K/V dispatch reduction from Step 15 remains experimental. A future version can select among the original packed buffers inside a dispatch to avoid the duplicate 396 MiB. For attention, the pinned generated Metal repeats page address resolution in score and value loops. A useful experiment would compare identical page layouts and lengths with stock, including fragmented and partial pages. At 4,096 keys the pinned selector uses 256 workgroups; at 4,097 it uses 136. Holding length and split geometry fixed is necessary to isolate any page-address reuse benefit.

## Files

The compact review ZIP contains the protocol, role and whole-response timings, execution receipts, numerical ledgers and checksum manifest. Full native FP32 outputs are in the local raw directory. The experimental branch bundle contains the source and compact evidence on branch `perf/step16-projections`, based on NNJava commit `559b2bf`. The canonical repositories were left on their original branches.
