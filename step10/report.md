# Step 10 — real Llama 3.1 8B inference on an M4 Max

**Result.** NNJava now runs the complete Step 6 checkpoint on checked native Metal and returns the full vocabulary. In the final matched comparison, opt-in prefill ran at 700.26 tok/s versus 764.72 for llama.cpp. Advancing decode from 4K ran at 47.22 versus 75.84 tok/s. Separate same-session Java trials confirmed a 2.46× prefill gain from FP16 reconstruction, saving about a second on a 512-token prompt. All nine positions met the frozen logits gate.

## Production integration

The local DynamisGPU `perf/1.15` branch fast-forwarded from `0d7c7f5` to `f379e1e`. This integrates the paged KV copy-on-write lifetime correction and the regression that verifies copied contents and device resource retirement. Replay stays in the Step 9 harness. The distinct NNJava workload uses ordinary checked submissions for every GPU call.

## Workload and measurement

The NNJava experiment loads the 4,920,738,944-byte Llama 3.1 8B Instruct Q4_K_M GGUF with SHA-256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. It reads 292 tensor descriptors, uses the actual 32 layers, FP32 RMSNorm weights and 64 RoPE frequency factors, and maps GGUF Q4_K and Q6_K through DynamisGPU's lossless GGML importer. The output head is a separate 128,256 × 4,096 Q6_K matrix with 525,336,576 weights. The native reference is llama.cpp `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` on the same machine.

Both engines use FP16 K and V, the same 4,224 teacher-forced IDs, including BOS, and no sampling. The tokenizer runs once outside the comparisons. Real GGUF embedding rows in Java are dequantized on the CPU and uploaded. Projections, RMSNorm, interleaved RoPE, causal grouped-query attention, SwiGLU, residuals and the vocabulary projection run through Metal. Java uses FP16 hidden activations, FP32 accumulation where provided by the primitives and FP32 logits. For this experimental model entry point the production NNJava CPU tensor backend stays independent. It does not implement the general throughput backend interface or a complete tokenizer/model-file product.

Each validation arm saves all 128,256 logits at positions 0, 63, 64, 511, 4095, 4096, 4159, 4160 and 4223. Before either engine ran, we froze the following engineering gates per position: every logit finite, RMS error at most 0.15, max absolute error at most 1.0, reference-to-Java KL at most 0.01 nat and mutual top-five inclusion for the top token. The report also gives exact top-one agreement. Those thresholds apply to this performance experiment and do not define general model quality.

The timed workload rebuilds a real 4,096-token prefix from eight 512-token batches, then consumes 128 new IDs in single-token calls with advancing KV state. Each engine synchronizes and copies a complete FP32 logit row into a caller-owned host array for each decode token and the final row of the separately timed 512-token prefill. Prefix construction, tokenization, loading, scoring and profiling are outside the throughput timers. The JVM includes ordinary embedding handling and readback copies; caller wall spans include those costs. Each engine has its own fresh process after validation, gets one complete warmup, and then runs in four matched pairs, with Java first in pairs one and four. AC power mode and coarse thermal state are sampled in the run ledger.

## Integrated conformance

Each profile below ran on the same integrated DynamisGPU revision `f379e1e2e85745d181ae29c7be1c371f5ba35511`, with no failures or errors. Metal, MoltenVK and lavapipe each ran the lifetime regression, preserved all 512 copied bytes and retired all four backing pools on the live device.

| Profile | Executed | Profile skips |
|---|---:|---:|
| Portable | 293 | 287 |
| Native Metal | 412 | 168 |
| MoltenVK | 415 | 165 |
| Cross-backend | 4 | 0 |
| lavapipe | 169 | 19 |

## Logit agreement

The first capture identified a benchmark logging defect: the reference saved its logit rows but omitted the consumed-token CSV. The gate rejected the attempt before any head-to-head timing. We changed the reference to record the actual token and position from each successfully evaluated batch and repeated both engines. The nine reference logit files from the two captures were bit-identical. The successful attempt contains token ledgers from both engines with the same SHA-256 as the frozen IDs, `739dd274ff9db7dd02db5f1133f29488846ac3ec1c967ea1c539279b84abab19`. Native logs confirm 33/33 layers offloaded to Metal including the output layer.

On the ordinary NNJava path all nine positions passed. Both engines produced finite FP32 values for all 1,154,304 compared logits and agreed on the top token and top-ten set every time. The largest per-position RMS difference was 0.03105 logit, the maximum absolute difference was 0.19317 and the largest KL was 0.000232 nat (values rounded upward). These observations cover one teacher-forced text and one checkpoint. [All positions, top ranks and hashes](evidence/baseline/parity/positions.csv) · [Reference offload and output receipt](evidence/baseline/llama/reference-receipt.json)

## Ordinary exact-weight route versus llama.cpp

These are aggregate rates: total tokens divided by total wall time across four matched trials. Each engine provided 512 measured decode tokens and 2,048 measured prefill tokens. The ratios use paired elapsed time.

| Workload | NNJava | llama.cpp | NNJava / llama.cpp elapsed | Range of paired elapsed ratios |
|---|---:|---:|---:|---:|
| 512-token prefill | 231.13 tok/s | 581.51 tok/s | 2.516× | 2.067–3.125× |
| 128 advancing tokens from depth 4,096 | 43.64 tok/s | 68.86 tok/s | 1.578× | 1.501–1.630× |
| Individual decode latency p50 / p90 | 22.05 / 26.09 ms | 13.69 / 16.77 ms | | |

The mean full-call decode gap was **8.39 ms per token** (22.916 versus 14.523). Prefill slowed over the session in both engines. The native reference ranged from 375 to 764 tok/s. The machine was on AC in Automatic mode and moved from nominal to fair during the timed rounds. The aggregate rates describe this alternating workload. [Per-trial rates](evidence/baseline/performance/trials.csv) · [Paired ratios](evidence/baseline/performance/paired-summary.csv) · [Thermal and order log](evidence/baseline/events.txt)

Fresh benchmark processes took 13.37 s (Java) and 0.41 s (llama.cpp) from launch to ready. Java eagerly repacks and uploads weights. llama.cpp can memory-map the warm file. From empty KV, the first BOS token from those resident processes took 156.0 and 21.9 ms respectively, inclusive of a full host logit return. These are single observations including lazy initialization. [First-token timings](evidence/baseline/first-token.csv)

## Where the Metal work goes

At positions 4,096, 4,159, 4,160 and 4,223, the mean labelled dispatch times per real decode token were:

| Stage | Calls or role | GPU ms/token |
|---|---|---:|
| Layer Q4_K projections | 192 matrices | 11.74 |
| Layer Q6_K projections | 32 matrices, V and down projections | 2.85 |
| Attention and KV | Decode, combine and write across 32 layers | 3.36 |
| Separate Q6_K vocabulary projection | 1 × 128,256 by 4,096 | 1.09 |
| Layer RMSNorm | 64 | 1.07 |
| RoPE | 64 | 0.25 |

The stage timers can overlap. These times locate work; adding them would not recover caller latency. Across the four positions, instrumented wall times ranged from 0.986× to 1.074× their ordinary controls. For the single prompt trace, the instrumented pass took 0.747× its preceding ordinary control. Run-to-run variation precludes an isolated estimate of prefill profiling overhead. On the 512-token pass, the Q4_K and Q6_K layer products carried **1,950 ms** and **323 ms** of labelled dispatch time. Vocabulary projection took 1.31 ms. This selected the explicit FP16-reconstruction route on the 224 layer projections as the next GPU experiment. [Per-stage means](evidence/baseline/performance/profile-groups.csv) · [Profiling controls](evidence/baseline/performance/profile-overhead.csv)

## Real-checkpoint prefill optimization

The experiment used one reusable **112 MiB** FP16 scratch buffer. For exactly 512 activation rows it unpacked each eligible layer weight matrix into that scratch on the GPU and ran the existing dense FP16 GEMM with the same epilogue. The original packed matrices stayed resident. At load time a conservative bound examined each Q4_K and Q6_K block for finite FP16 range. All 224 layer projections qualified. The vocabulary head and single-token projections used their ordinary packed algorithms. The option is explicit. Reconstructing a weight rounds it to FP16, including subnormal rounding, and the dense GEMM can accumulate in a different order. Range or scratch ineligibility falls back to the ordinary route. [Opt-in contract](prefill-reconstruction.md)

The candidate passed all nine full-vocabulary positions against **both** llama.cpp and ordinary NNJava. Against llama.cpp, worst RMS was 0.03352, worst absolute error 0.21209, and worst KL 0.000262 nat. Against ordinary NNJava, the corresponding maxima were 0.00442, 0.01893 and 0.00000563 nat. All three outputs agreed on each top token and each top-ten set on this sequence.

| Same-session NNJava A/B | Packed route | FP16-reconstruction route | Paired speedup |
|---|---:|---:|---:|
| 512-token prefill | 303.15 tok/s | **745.62 tok/s** | **2.460×**, individual pairs 2.379–2.511× |
| 128 decode tokens after the 4K prefix | 48.03 tok/s | 48.06 tok/s | 1.0005× |

The candidate saved **1,002 ms per 512-token prompt**, winning all four comparisons. The changed arithmetic affected the prefix's KV history, which the subsequent decode consumed. Both sets of model-level comparisons stayed inside the frozen gates. The decode kernels themselves were the same. This confirms the Step 9 synthetic prefill result on the full checkpoint, including the vocabulary head. [Paired trials](evidence/prefill-candidate/candidate-pairs.csv) · [Against llama.cpp](evidence/prefill-candidate/parity-llama/positions.csv) · [Against ordinary NNJava](evidence/prefill-candidate/parity-nnjava/positions.csv)

## Final head-to-head with the qualified prompt route

In a fresh four-pair run using the FP16-reconstruction option, the two engines processed the same checkpoint, prefix, advancing positions and full-vocabulary host outputs. The timings below were measured together. Thermal status was fair at every recorded boundary.

| M4 Max, warmed | NNJava | llama.cpp | NNJava share of reference throughput | Mean extra NNJava wall time |
|---|---:|---:|---:|---:|
| 512-token prefill | **700.26 tok/s** | **764.72 tok/s** | **91.6%** | 61.6 ms per prompt |
| 128-token decode after 4K | **47.22 tok/s** | **75.84 tok/s** | **62.3%** | 7.99 ms per token |

The paired prefill elapsed ratios ranged from 1.072× to 1.125×. Decode ratios ranged from 1.593× to 1.624×. Mean decode latency was 21.18 ms versus 13.19 ms. The within-Java result of 745.62 tok/s and the final 700.26 tok/s come from separate rounds. The within-Java comparison measures the optimization. This final head-to-head measures the remaining real-model gap. [Trial results](evidence/optimized-duel/performance/trials.csv) · [Paired timing summary](evidence/optimized-duel/performance/paired-summary.csv) · [Raw token timings](evidence/optimized-duel/tokens-timed.csv)

## What to work on next

For 512-token prefill on this model, keep FP16 reconstruction available as a deliberately selected precision mode. Extend its validated shape range only when those additional prompt lengths have their own measured crossovers and logit checks. Single-token decode still reads all 32 layers' projections. Profile the Q4_K products by role and shape against their own packed-byte bandwidth, beginning with the large feed-forward matrices, and validate any kernel candidate through the same advancing-token and full-logit protocol. The measured vocabulary-head time is smaller than the complete 4K decode gap.

The experiments use one model and sequence on the 40-core M4 Max. They do not cover unconstrained generation, other M4 variants, DGX Spark, longer-context behavior or steady-state, hour-long thermals. The model loader and session live on the isolated local NNJava performance branch. NNJava's general GPU backend, tokenizer and production packaging remain separate work.

## Verification and source custody

The ordinary benchmark used NNJava commit `b109313` and the integrated DynamisGPU `f379e1e`. The candidate trial used NNJava `380b92c`. The final comparison uses the same candidate kernels and guarded NNJava layer implementation. The branches preserve this distinction so the experimental reconstruction does not silently change the default. The first, incomplete capture remains in the evidence index. [Build, rerun and verify](README.md) · [Evidence checksums](evidence/SHA256SUMS)
