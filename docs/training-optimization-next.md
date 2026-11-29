# Training optimization priorities

The [2026-11-28 real SmolLM2 LoRA measurements](pretrained-fine-tuning-validation-2026-11-28.md)
establish the baseline for the next implementation batches. This plan prioritizes
measured costs within PERF-01, DATA-02 and LM-14; the broader
[feature roadmap](roadmap.md) retains independent architecture, precision and
release milestones. [Batch 1 is implemented, qualified and measured](gradient-readback-batching-validation-2026-11-28.md).
[Batch 2's first call-scoped reuse slice is also qualified and measured](matrix-scratch-reuse-validation-2026-11-28.md).
Broader PERF-01 work remains open; the next planned batch measures packing under DATA-02.

## 1. Batch finite checks and norm readbacks — PERF-01, completed

**Why first:** one update downloads only 1,264 logical bytes through 372 calls.
Clipping checks 120 gradients and reads their 120 norms individually; the
optimizer separately checks all 120 gradients. This is a latency/coordination
candidate, not a transfer-bandwidth problem. Counters alone do not measure its
share of step time.

Collection-level validation now uses existing numerical operations and provider
capabilities. Clipping batches finite flags and norm results; optimizers batch
their checks independently. Each phase reads a compact result vector instead of
one scalar per parameter. CPU/Metal selection remains explicit, with no NNJava
shaders or float atomics.

Preserve these semantics:

- Deduplicate tied leaves, skip frozen/missing gradients, and retain parameter
  iteration order. Validate shapes, dtype, schedule and all candidate gradients
  before changing parameters, moments or optimizer counters.
- Reject nonfinite gradients through standalone optimizers as well as `Trainer`.
  Do not remove the optimizer check based on a previous clipping call: gradients
  can change between calls.
- Combine the same per-gradient norms in the existing ordered `Math.hypot`
  sequence. Preserve overflow recovery for finite gradients whose FP32 norm
  overflows, and keep the same FP32 clipping factor and exact-mode result.
- Keep temporary ownership/completion safe on success and exceptions. An invalid
  gradient must leave all parameters, moments and counters unchanged.

Add meaningful checks for late nonfinite gradients, overflow recovery, tied
parameters, missing gradients, clipping/no clipping, direct optimizer usage,
accumulation tails and checkpoint resume. Rerun the eight-case real-model oracle
before accepting performance measurements. A finite-check caching or trust-token
API would need a separate mutation/lifetime design; it is outside this batch.

**Completion:** reduce those 360 individual readbacks to a small bounded number
per update, retain all numerical/failure gates, and publish the new readback,
allocation, time and memory reports against the identical recipe. Claim a speed
gain only if repeated timing supports it; a lower call count is not sufficient.

**Verified result:** all eight real-model cases and independent PyTorch checks
pass with original final checkpoint hashes. Total downloads fall 372→15;
ordinary exact/throughput Metal time falls 14.6%/8.8% in alternating two-fork
comparisons. CPU timing is effectively unchanged, and observed memory peaks
retain the original policy. See [results and raw evidence](gradient-readback-batching-validation-2026-11-28.md).

The implementation packs existing `IS_FINITE`/`ALL` and `NORM2` scalar results
using `CONCAT`, without a new backend SPI or numerical kernel. Each batch uses one
context, at most 256 tensors and 2,097,152 input elements (one larger gradient is
handled alone). Clipping reads flag/norm vectors separately; optimizers independently
read their own flag vector before any update. The 120-gradient LoRA recipe fits
one batch, reducing its 360 validation/norm readbacks to three. Exact norm order,
overflow recovery and the existing provider subnormal policy remain unchanged.

## 2. Reuse allocation and submission resources — PERF-01, first slice completed

After batch 1, ordinary execution requests 8,099 logical tensor allocations and
469,479,312 cumulative payload bytes per update. Two-block recomputation requests
10,409 and 611,963,232 bytes. These are cumulative requests, not simultaneous resident size.

Profile provider allocations, kernel/submission scheduling, broadcasts and
temporary reuse. Apply bounded arena/scratch reuse through the existing
DynamisGPU runtime, preserving NNJava context, tensor and submission ownership.
Do not infer that every logical allocation requests a new native allocation.

Start with one measured, reusable buffer or submission boundary. Check queued
completion, cancellation, exceptions and context closure. Removing segment
synchronization can keep recomputation graphs/resources alive longer and raise
peak memory; measure it under an explicit memory limit before changing policy.
Maintain deterministic accumulation, exact-provider bits and throughput bounds.

**Completion:** report logical and native allocation counts, step-time samples
and memory separately. Demonstrate resource cleanup and retained recomputation
memory benefits; reject speed improvements that silently change memory policy.

The first implementation reuses three role-specific zero-offset buffers within
one throughput batched matrix product. Each input slice is copied before its
GEMM, and each result is copied to its output slice before scratch is overwritten.
Scratch recording handles close at the end of that logical call; upstream
commands/recordings retain native storage through execution or abort. There is
no cross-call cache, new submission grouping, or changed numerical kernel. Native
tests cover distinct heads, tiled shapes, broadcasts/strides, allocation/submission
failures, delayed completion and capture/replay/abort. [Matched qualification and measurements](matrix-scratch-reuse-validation-2026-11-28.md)
now accept this scoped change: ordinary/checkpointed throughput device allocation
requests fall 35.7%/36.3%, with unchanged original checkpoints and reserved memory.
Observed throughput timing differences are only 1–2%, with substantial control
variability. No large end-to-end speedup is claimed. Logical allocations and
submissions are unchanged; broader allocation/submission work remains open.

## 3. Measure packing, then add length/token-budget batching — DATA-02

The fixed qualification recipe pads 56.6% of training input slots. Existing
document-aware packing already supplies attention masks, positions, loss masks
and deterministic resume. First measure it on a declared, less sparse corpus;
then implement length-aware/token-budget batching if measurements justify it.

Packed documents must preserve attention isolation, original-token response
masks, valid-token weighting and exact mid-window resume. Report supervised
tokens, actual input tokens and padded slots separately. A new corpus or batching
policy forms a new benchmark cohort, with new hashes and its own CPU oracle;
do not compare changed work to the current update rate as a kernel speedup.

**Completion:** packed and unpacked objective/gradient checks, varying token
counts and partial batches, restored loader/shuffle state, padding/utilization
metrics, and matched CPU/Metal measurements on the new cohort.

## 4. Profile vocabulary readout and checkpoint costs — LM-14 / PERF-01

The 49,152-token dense readout still processes positions with ignored targets.
Profile its forward/backward cost before selecting a selected-position or
chunked-loss design. Preserve causal target alignment, tied weights, token
normalization, reference gradients and checkpoint compatibility. Kernel counts
alone cannot attribute wall time to the output head.

Full self-contained checkpoints currently save in roughly 1.1–1.5 seconds and
restore in 1.4–1.9 seconds. Adapter save includes a full base fingerprint and takes
about 1.1–1.3 seconds. Consider immutable-base fingerprint reuse or a base-bound
adapter training-checkpoint format after the hot-path batches. Any design must
detect base mutation/wrong assets and retain existing portable full archives;
these IO measurements do not affect the recorded update times.

## Shared acceptance and boundaries

Use the same pinned model, dataset, initialization, eight updates and CPU oracle;
record separate immutable source/artifact identities for baseline and candidate.
Run scalar/SIMD CPU and exact/throughput Metal with
checkpointing off/on; preserve frozen-base, gradient, moment, dropout, portable
adapter, merge/unmerge and byte-identical resume gates. Repeat the independent
PyTorch check when mathematical paths change. Keep PyTorch verification-only.

For each accepted change, retain two fresh timing forks with three warmups and
five measured updates each, plus separate untimed diagnostics. Alternate matched
baseline/candidate runs when evaluating small gains. Report raw samples, logical
counts, native memory observations and their measurement limits; never time a
diagnostic proxy. Keep dependencies at Vectrix 4.1.0 / DynamisGPU 1.14.1 unless a
separate upstream change becomes necessary and is documented.

Full-parameter real-model training, QLoRA, mixed precision, offloading,
long-context/large-corpus qualification, Vulkan and distributed training remain
separate work. The longer Q4_0/FP16 inference numerical gate and final release
acceptance remain open independently of these training optimizations.
