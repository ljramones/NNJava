# Step 13 NNJava prefill accuracy

The current NNJava mixed Q4_K/Q6_K Metal runner reproduces both Step 12 failures on the M4 Max. All 135 full-vocabulary SHA-256 comparisons with the Step 12 archive matched. That covers 45 retained positions from each of llama.cpp, NNJava with packed prefill, and NNJava with direct FP16 weight reconstruction. The weighted error gate counts and worst affected positions reproduced on the updated NNJava checkout.

| Prefix and zero-based position | Native versus packed KL | Native versus direct KL | Limit |
|---|---:|---:|---:|
| Legal 388 | 0.0217412 | 0.0229613 | 0.0100000 |
| Technical 102 | 0.0112005 | 0.0123386 | 0.0100000 |

Both NNJava routes pass 43/45 native comparisons and pass against each other at all 45 positions. The worst packed-versus-direct KL was 0.000221 nats. Packed agreed with native on the top token at 37 positions, direct at 38, with 44 agreements between the NNJava routes. Four of the prefix and four of the suffix positions per text were selected specifically for small native top-two margins. These agreement counts characterize the selected panel.

NNJava main was 559b2bf. The GGUF Metal module in that revision matches the Step 12 implementation. The native control used the pinned real Llama 3.1 8B Instruct Q4_K_M checkpoint and all 128,256 vocabulary logits. The original numerical contract requires KL ≤0.01 nats, vocabulary RMS ≤0.15 logits, maximum absolute error ≤1 logit, finite outputs and reciprocal top-five membership. Independent estuary text and selection rules were frozen before evaluating a precision candidate. Position 63 in each failing text is the passing control for the upstream diagnosis.

Both failing positions move probability away from the token that actually comes next in the document. On legal 388 its probability fell from 53.16% in llama.cpp to 43.67% with packed NNJava. On technical 102 it fell from 41.17% to 34.15%. Conditional redistribution between the two leading native tokens accounts for 97.4% and 89.5% of the packed-route KL respectively. A separate CPU calculation divided each archived final normalized vector by its per-channel learned gain, then normalized its length. The resulting unit-vector distances were 0.03238 and 0.03438. Final FP16 output rounding could explain at most 0.00072 of either distance. This calculation cancels a shared scalar RMS denominator.

A scalar interpolation of the packed logits toward the native logits needs to remove 32.0% of the observed difference to reach the legal KL gate and 5.56% to reach the technical gate. Restoring the technical native leading token would require removing 97.6% along the same direction because the native margin was just 0.00741 logits. These interpolation results specify a scale for interpreting precision experiments. They do not predict the effect of a particular GPU change.

## Independent text

The estuary prompt supplied 512 fresh prefix tokens and 64 teacher-forced suffix tokens. Before evaluating NNJava we froze the text, the token ledger and the rule for taking seven fixed anchors plus the four smallest native top-two margins on either side of the prefix boundary. Across the 15 selected positions, packed and direct each pass 15/15 against native, agree with native on the top token 14/15 and agree with each other on the top token 15/15. Maximum native KL was 0.000471 for packed and 0.000463 for direct. Maximum packed/direct KL was 0.00000485. Across the four texts both routes pass 58/60 against native. For all 60 positions direct passes against packed. The original legal and technical failures remain the gate for a numerical change.

## Locating the discrepancy

The captures cover 1,544 matched intermediate rows across the two failures and two passing controls. All eight observed, ordinary and uninstrumented full-vocabulary vectors agreed byte for byte. Native token embeddings agreed in all 16,384 coordinates with an independent CPU decode of their GGUF rows. Every NNJava embedding matched that decode rounded to FP16.

Replaying the complete final residual through the same FP32 RMS normalization and the same CPU Q6_K vocabulary projection leaves the two original failures. The CPU head reconstructs the original packed GGUF weights into FP32, accumulates the dot product in double and writes full-vocabulary FP32 logits. The common final operators explain at most a small part of the measured change in these comparisons.

| Text, position | Ordinary KL | Common normalization and head KL | Relative residual L2 before final RMSNorm |
|---|---:|---:|---:|
| Legal 388 | 0.0217412 | 0.0215806 | 3.25% |
| Technical 102 | 0.0112005 | 0.0111029 | 3.47% |
| Legal 63, passing | 0.0000000185 | 0.0000000180 | 2.70% |
| Technical 63, passing | 0.0016108 | 0.0016198 | 2.69% |

The first block already separates the residual trajectories. In legal 388 the embedding differs by 0.0212% in relative L2, attention output by 0.128%, the post-attention residual by 0.398%, and the end-of-block residual by 0.481%. Technical 102 shows 0.0226%, 0.110%, 0.493%, and 0.522% at the same points. Divergence increases again in the late blocks. The legal residual grows from 1.51% after layer 23 to 3.25% after layer 31. The technical residual goes from 2.28% to 3.47%. The passing controls also reach roughly 2.7%. Whether the resulting direction crosses the logit gate depends on the token probabilities.

## Counterfactual residual substitutions

At each predeclared boundary the intervention replaced NNJava's full 512-row, 4,096-channel residual with the native residual rounded to FP16. NNJava performed all subsequent work. This replaces the information from the earlier layers for the whole causal prefix. It neither changes individual block weights nor singles out a particular kernel.

| Source of residual passed to remaining NNJava layers | Legal 388 KL | Technical 102 KL |
|---|---:|---:|
| Ordinary packed | 0.021741 | 0.011200 |
| Native after layer 0 | 0.018727 | 0.010282 |
| Native after layer 7 | 0.013017 | 0.005777 |
| Native after layer 15 | 0.002780 | 0.004492 |
| Native after layer 23 | 0.000585 | 0.000234 |
| Native after layer 30 | 0.00000266 | 0.0000206 |
| Native after layer 31 | 0.000000048 | 0.000000416 |

The first tested boundary that removes the technical KL failure lies after layer 7; legal requires the boundary after layer 15. Both passing controls stay within the gate under all substitutions. Layer 15 replacement restores legal's native leading token. Technical retains an opposite top-two order after the layer 30 substitution, despite passing the KL gate; the native margin is only 0.00741 logits. With substitution after the last layer, both the gate and the leading token are restored. A separate CPU readout of the two native leading-token weight rows applied throughout the ordinary traces shows much of the final signed margin drift becoming apparent in layers 24–31. The transplant data establish that discrepancies entering those layers from earlier ones materially affect that drift.

## Comparing each engine with the checkpoint arithmetic

An independent CPU replay sampled four positions in layers 0, 1, 7, 15, 23, 30 and 31. It dequantized each original GGUF weight row using GGML's CPU decoder. For each engine it applied the same matrix to that engine's own captured input with a double dot-product accumulator, carried through the measured residual or gate inputs, and wrote FP32. There are 308 matched operation comparisons, including normalization and RoPE. For each engine the local error below is the Euclidean distance from that common operator on its input, divided by the norm of the observed native output. The interpretation concerns the tested operators. The independent CPU replay does not run an entire transformer.

| Operator | Native 512-row median local error | NNJava packed 512-row median local error |
|---|---:|---:|
| Q/K/V projection | 0.128% | 0.0206% |
| Attention output projection + residual | 0.322% | 0.0207% |
| FFN up projection | 0.526% | 0.0207% |
| FFN gate, SiLU × observed up output | 0.351% | 0.0205% |
| FFN down + residual | 0.0237% | 0.0207% |

In the first block's attention output projection plus residual, the native results differ from the CPU replay by 0.394% at legal 388 and 0.490% at technical 102. The corresponding NNJava errors are 0.0211% and 0.0228%. Subtracting the difference explained by the two inputs, the remaining vector accounts for 98.4% and 98.9% of each observed post-attention residual difference when projected onto that difference. This gives a concrete early source. The model contains many of these products. The layer inputs, attention and downstream nonlinear operations also influence the final discrepancy.

## Native batching and the wider residual trial

The independent CPU evidence motivated a four-way check on unchanged GGUF weights and identical teacher-forced tokens. Each engine also ran synchronously in single-token mode from an empty sequence to the same two positions. Causality makes the future tokens in the 512-row batch irrelevant to these outputs. Both engines retained FP16 KV. The native compile logs show the Q4_K/Q6_K matrix kernels for the 512-row graph and the corresponding matrix-vector kernels for one-row execution. The experiment changes the whole execution shape, including attention and prefix handling, so it does not identify the individual instruction or accumulation format behind the native difference.

| Forward KL, with reference first | Legal 388 | Technical 102 |
|---|---:|---:|
| llama.cpp 512 vs NNJava packed 512 | 0.0217412 | 0.0112005 |
| llama.cpp 512 vs llama.cpp one row | 0.0239526 | 0.0104797 |
| llama.cpp 512 vs NNJava packed one row | 0.0217270 | 0.0117251 |
| llama.cpp one row vs NNJava packed 512 | 0.0000693 | 0.0000386 |
| llama.cpp one row vs NNJava packed one row | 0.0001454 | 0.0001066 |
| NNJava packed 512 vs NNJava packed one row | 0.0000299 | 0.0000301 |

The native 512-row and one-row runs disagree on the top token at both original failures and exceed the declared KL gate against one another. The other three executions all give the same top token at both positions. NNJava's packed path therefore tracks native one-row behavior closely at these examples. Native 512 remains the sealed acceptance reference. These observations and the per-operator CPU results give a technical reason to record native batch size and preserve both references for future reproductions.

A diagnostic NNJava graph promoted the persistent residual stream, RMSNorm inputs and residual epilogue outputs to FP32 while preserving stock FP16 embeddings, other activations, and KV. On the original panel its packed route still passed 43/45. KL was 0.0250625 at legal 388 and 0.0103354 at technical 102. Its direct route passed 42/45, failing those same positions plus legal 499 (0.010337). On the independent estuary prompt both widened routes passed all 15 positions. The original packed/direct public modes had already passed all 15. Widening the residual is unsuitable as a correction to the measured gate.

**Disposition.** Retain NNJava's packed public path and the explicit FP16 prefill opt-in. Preserve both numerical failures against the exact native 512-row configuration and the native self-comparison as regression evidence. Use a declared reference precision and batching configuration when qualifying future model changes. The present evidence supports no precision or kernel change to force NNJava to reproduce those two native 512-row decisions.
