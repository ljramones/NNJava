# NNJava 0.2.0 release notes

Released 2026-12-12 as the GitHub Maven bundle `nnjava-0.2.0-maven.zip` (release `v0.2.0`). Every required
acceptance gate in the [release manifest](../release/manifest.json) is closed.

**Install:**
1. Install the Vectrix 5.0.0, DynamisGPU 2.1.0 and DynamisMLKernels 0.2.0 bundles.
2. Check `nnjava-0.2.0-maven.zip` against its published SHA-256, extract it, and run `python3 install.py`.

The [release guide](release-guide.md) describes how the bundle is built and verified. What 0.2.0 carries over unchanged
from 0.1.0 (capabilities, migration and operational boundaries) is in the [0.1.0 notes](release-notes-0.1.0.md).

## What changed: contract v2

0.2.0 moves NNJava onto the contract v2 kernels of DynamisMLKernels 0.2.0 and the DynamisGPU 2.1.0 runtime.
- **Quantized reference (C2.1):** the twin of the Q4_0 projection sums in 16 accumulators, contract v2's GEMV order. Its references carry a `-v2` id. The tiny GGUF fixtures were regenerated, and the `Q4-FP16-LONG` pins moved to the `-v2` fixtures.
- **GPU sampling (C2.7):** each row's draw is keyed on its absolute position in the sequence. The same seed therefore draws differently from 0.1.0, and a row draws the same whether it is decoded alone, verified or batched.
- **Reproducible mode** (`-Ddynamisgpu.reproducible=true`): decode attention follows C2.4's partition (32·NSG streams, set by key count alone), and the activations use the kit's fixed functions.

## Accepted numerical scope

`Q4-FP16-LONG` (Q4_0 weights, 512+40 SmolLM2 tokens) is closed by tier, as in 0.1.0, with a new gate for the exact tier.
- **Throughput tier:** production kernel selection, within the documented maximum absolute error of 0.050 of the FP32-attention oracle. Measured 0.0378 (paged FP16, ordinary and recorded).
- **Fixed FP32 KV:** within 0.048 of the same oracle. Measured 0.0323.
- **Exact tier, new gate:**
  - **The gate:** byte equality with a CPU twin composed from DynamisMLKernels' twins: `QuantizedGemm`'s reference order, reproducible attention and the fixed activations. A torch FP32 run is now a tolerance check (top-1 and KL at llama.cpp's thresholds), no longer the gate.
  - **Results:** 40 of 40 rows byte-identical for paged FP16 and its recorded replay on Metal; torch top-1 40/40, worst KL 5.53e-6 nats.
  - **Coverage:** the C2.2 prompt boundaries (16/17 and 48/49 rows), a long prompt and a C2.4 partition change. It also covers MoltenVK, and lavapipe in CI: 6 trajectories, 57 of 57 rows. Negative controls (broken variants of the twin) must fail; they run on recorded trajectories (`ExactTierTwinDumps`).
- The bounds' derivation is unchanged: [Q4_0 with fixed FP32 KV](q4-fixed-fp32-kv-2026-12-09.md) and the [tier decision](q4-fp16-long-tiers-2026-12-08.md).

## Known gap

**Reproducible-mode SiLU near the subnormal range** (from DynamisMLKernels 0.2.0).
- **The issue:** SiLU is `x · sigmoid(x)` with the kit's software sigmoid. For x in about [−88.7, −87.3], the sigmoid is subnormal.
- **Effect:** devices that flush FP32 subnormals to zero return −0 there, where the CPU twin returns about −1e−37. Native Metal and MoltenVK on the M4 Max flush in exactly x ∈ [−88.722, −87.337].
- **Exposure:** the exact-tier gates report their lowest SiLU input. The `Q4-FP16-LONG` fixture's is −25.9, with 0 inputs in the gap.
- **Fix:** DynamisMLKernels 0.2.1 floors the sigmoid at 0 below −70.

## Tooling

- The release, benchmark and qualification tools read the DynamisGPU version from the POM instead of a fixed `2.0.0`.
- The torch reference environment lives in a durable directory (`$NNJAVA_REFERENCE_HOME`, default `~/.cache/expresso-bench/nnjava-reference`), built from a hash-pinned lockfile.
- CI runs the exact tier's twin gate on lavapipe and on the Metal runner, in addition to the throughput tiers.
