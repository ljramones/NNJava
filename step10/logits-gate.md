# Step 10 teacher-forced logits acceptance

Frozen 2026-11-27 before collecting or inspecting NNJava or llama.cpp model logits. This is an engineering acceptance criterion for a matched checkpoint and token sequence. Passing makes a timing comparison meaningful; the gate measures agreement at the sampled positions.

Evaluate complete 128,256-entry natural, pre-softmax FP32 logit vectors at zero-based input positions 0, 63, 64, 511, 4095, 4096, 4159, 4160 and 4223. A vector predicts the token following that position. Each vector must be finite on both engines. Compute each metric with double-precision arithmetic against llama.cpp and select rank ties by ascending vocabulary ID.

Every position must meet all five conditions:

- RMS difference across the vocabulary at most 0.15 logits.
- Maximum absolute difference across the vocabulary at most 1.0 logit.
- KL divergence from the llama.cpp softmax to the NNJava softmax at most 0.01 natural-log units.
- The llama.cpp top token appears in the NNJava top five.
- The NNJava top token appears in the llama.cpp top five.

These thresholds allow moderate floating-point accumulation differences, cap individual errors, and constrain both total probability distortion and the tokens most likely to change decoding. They were set without reference to either engine's observed output. Report exact top-1 agreement, the top-1 versus runner-up margin for each engine, both top-1 cross-ranks, top-10 intersection and IDs. A failure at any sampled position closes the timing gate. Preserve the scores and inputs to diagnose it.
