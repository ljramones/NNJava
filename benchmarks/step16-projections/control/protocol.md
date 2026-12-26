# Step 16, exact-weight Metal decode

Run on the same Llama 3.1 8B Instruct Q4_K_M checkpoint and 4,224 token IDs as Step 15. Serialize every hardware job under the shared benchmark lock. Keep stock Q/K/V as the default. The code here is a benchmark overlay against NNJava 559b2bf and the Step 14 public runtime. Keep the candidate kernels and selectors independent of the canonical worktrees.

## Screen

At position 4,160, compare actual Q and O independently across 32 distinct Q4_K weights. O must include its residual; Q writes the plain FP16 result. For down, test one, two and four outputs per SIMD group separately for the 16 Q4_K and 16 Q6_K weights. Preserve each fixed accumulation order and FP16 epilogue and compare every output byte with the saved model tensor. Stock's two-output layout is the comparator for all widths.

Use two fresh JVMs, 20 adjacent stock/candidate pairs each, 10 in either order. Pass an isolated option only if both forks save at least 1% median paired GPU time, win at least 15/20, and save time in each order. Retain exactness failures. Choose the passing width with the best pooled median relative saving for each down format. A failed role does not block the other roles.

## Whole model

Carry each exact screen winner independently to the ordinary Java decode call. Use one resident model and one KV cache per Java process. Select a route outside the timed response. Run two fresh Java/native process sets, four matched blocks each. In each block warm each arm with a complete 128-token response immediately before timing its next response; rotate stock, candidates and the native reference. Reverse the first process set's per-block order in the second set. Each arm must reproduce its reference for the prefix and all advancing tokens at positions 4,095–4,223, return 128,256 FP32 logits each time, and demonstrate actual candidate execution. Record each block's first call, absolute milliseconds and native share.

Retain an individual option for further qualification if it wins at least seven of eight whole-response blocks and saves time in both process sets. If at least two independent options pass, repeat the same qualification on their combination in fresh processes. Report order effects, memory costs and a 512-token prefill control. Per-token cost on this fixture is the release decision input. Each test covers this particular checkpoint, runtime and Metal device. No promotion or publication is part of the experiment.
