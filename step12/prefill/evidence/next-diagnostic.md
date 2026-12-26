# Localizing a shared packed/reconstructed prefill discrepancy

The frozen failures are at legal position 388 and technical position 102. The top-two token logit gaps for native / packed NNJava / reconstructed NNJava were +0.30420 / −0.12606 / −0.13919 for legal token IDs 374 and 33511, and +0.00741 / −0.30587 / −0.32563 for technical IDs 220 and 578. Across both roots the direct-to-packed difference in these gaps is smaller than the native-to-packed difference. KL remains a full-vocabulary metric. [Top candidate logits and probabilities](scores/failure-probabilities.csv)

## Graph boundaries already verified

Both arms use the same 32 physical layers and GGUF packed codes and scales. NNJava repacks those codes for DynamisGPU, converts each embedding row to FP16, and stores the residual stream, RMS outputs, Q/K RoPE intermediates, attention results, feed-forward outputs and final normalized head input in FP16. RMS weights are FP32. Both arms use the same packed Q6_K vocabulary head with one FP16 input row and one FP32 logit output. For a 512-row prefill only the 224 eligible layer products may change under the direct route. The graph uses adjacent-pair RoPE with GGUF rope_freqs.weight factors and FP16 cached K/V.

Step 11's captured graph from the pinned native Metal libraries shows the operands joining the residual additions and feeding the layer normalizations, RoPE and vocabulary head are F32 at those named boundaries. The native KV views are F16, and the actual result_output weight is Q6_K. GGML's choice of internal arithmetic cannot be inferred from the graph tensor type alone. The Step 11 inventory was a single-token decode graph. Read types, dimensions and strides from the actual prefix graph when making a multi-row capture.

## Small diagnostic after reference controls

Start with the sealed sparse and single-return reference check. In the native graph, last-layer GET_ROWS feeds the final residual/FFN region, so requesting every prompt logit can change the shape of work before the vocabulary multiply. Compare full vectors for the same 512 inputs under all-output, selected-output and single-output requests; publish any change in the original pass/fail verdict separately.

If the discrepancy persists under an ordinary one-row native return, capture only the two failing rows, first on packed NNJava and native. In NNJava append, read the 4,096 FP16 elements left in the normalized head-input buffer after the ordinary logits reach the caller. The dedicated readback occurs in a second submission, after the vocabulary result is complete. On native, obtain the 4,096-element result_norm from the evaluated GGML graph with the same requested output index. Confirm the callback tensor type, strides and GGUF role. Keep the original unfenced single-return outputs as controls. A callback can change graph fusion. Check the full observed logits against those controls and disclose any change.

Decode only the four named output.weight rows from the original GGUF using GGML's pinned Q6_K row dequantizer. Compare those row bytes with DynamisGPU's GgufBlocks reconstruction. For a given pair of candidates define the canonical gap as an accurate binary64 sum of the 4,096 products (w1[j] − w2[j]) × h[j], where h is the normalized input from an engine. For each engine also calculate its actual gap from its published raw FP32 output. Their observed gap difference decomposes into three signed terms:

1. Canonical NNJava gap minus canonical native gap, the contribution visible in the pre-head activations.
2. Actual NNJava gap minus canonical NNJava gap, its head's residual relative to the common calculation.
3. Canonical native gap minus actual native gap, the native head's residual relative to the same calculation.

For scale, compute the same canonical dot using the native input rounded once to FP16. If pre-head differences explain the gap, capture residuals after layers 0, 7, 15, 23 and 31 and the associated normalizations before selecting an operation to change. If head residuals dominate, run the same head inputs through both multipliers and contrast their actual accumulation with the common dots. Continue to use all-vocabulary KL and the unchanged thresholds for any qualification decision. These four rows can localize these decisions; they cannot substitute for the acceptance test.

The conditional probe and scorer are frozen in NeuralNetworks commit `4a71b11`. They preserve one ordinary and one observed full-vocabulary vector per engine and compare both SHA-256 digests to the previous same-engine output. The native callback selects only result_norm and checks FP32, contiguous storage and a single 4,096-element row. A preliminary CPU-only check independently reconstructed every FP32 weight from all four relevant Q6_K head rows with both GGML and NNJava. All four rows matched bit for bit.
