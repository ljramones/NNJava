# Gradient readback batching — 2026-11-28

PERF-01's finite-check/norm batching slice is implemented and qualified. On the
same real SmolLM2 LoRA recipe, total host downloads fall from **372 to 15 per
update**, and Metal update time falls **14.6% in exact mode** and **8.8% in
throughput mode** without activation checkpointing. Checkpointed Metal improves
**14.4%** and **7.8%** respectively. Every final provider/policy checkpoint matches
the original implementation byte for byte.

## Implementation and preserved behavior

`Gradients` packs existing `IS_FINITE`/`ALL` and `NORM2` scalar results with
`CONCAT`. Clipping reads finite flags and norms separately; `BaseOptimizer`
independently revalidates all gradients before any parameter, moment or counter
update. The 120-gradient recipe replaces 360 validation/norm downloads with
three. Twelve other downloads, including metrics and input validation, remain.

The same per-gradient FP32 norms are combined in the original parameter order
with `Math.hypot`. Tied leaves are deduplicated; frozen/missing gradients are
skipped. Norm overflow retains the exceptional full-gradient read and
double-precision recovery. Existing provider subnormal policies remain unchanged,
including Apple's flushing of subnormal clipping scale factors.

Batches stay within one execution context and at most 256 tensors/2,097,152
input elements. A larger individual gradient gets its own batch. These limits
bound queued reduction work rather than guaranteeing a total memory ceiling.
The collection overload of `Gradients.requireFinite` borrows its inputs without
changing or closing them. There is no new backend SPI, numerical kernel,
CPU fallback or dependency upgrade.

## Matched experiment

Java 25.0.4, Apple M4 Max, Vectrix 4.1.0 and DynamisGPU 1.14.1. The
[original qualification recipe](pretrained-fine-tuning.md) is unchanged: full
30-layer SmolLM2-135M, FP32 execution, full 49,152-token vocabulary, 134,515,008
frozen base values and 230,400 trainable query/value LoRA values. Eight updates
use rank 4, alpha 8, dropout .05, AdamW, clipping, batch size 1 and accumulation 2.
The original eight-training/four-validation-example fixture supervises four
targets while processing 64 padded slots per update.

Original jars and consumer classes were preserved and verified before installing
the candidate. Timing uses two fresh JVMs per implementation/provider/policy,
three warmup updates and five timed updates each: **32 timing workers and 160
samples total**. Each baseline/candidate pair reverses order in the second fork.
Separate diagnostic JVMs measure one update after warmup: **16 workers total**.
Both implementations use the same CPU oracle, data, initialization and consumer
classes. GPU module paths exclude the CPU backend.

Loading, evaluation, fingerprinting, persistence and reference snapshots stay
outside timing. Timed updates include batch construction/uploads, forward and
backward, accumulation, clipping, metrics, AdamW and completion.

## Measured update times

Medians combine 10 samples per implementation/provider/policy. Checkpointed means
two-block recomputation; ordinary execution disables it.

| Provider | Policy | Original, ms | Batched, ms | Time reduction |
|---|---|---:|---:|---:|
| CPU scalar | Ordinary | 5,896.4 | 5,888.0 | 0.14% |
| CPU scalar | Checkpointed | 8,002.7 | 7,977.0 | 0.32% |
| CPU SIMD | Ordinary | 1,705.3 | 1,705.2 | 0.01% |
| CPU SIMD | Checkpointed | 2,155.2 | 2,147.9 | 0.34% |
| Metal exact | Ordinary | 308.8 | 263.7 | 14.59% |
| Metal exact | Checkpointed | 362.1 | 309.9 | 14.42% |
| Metal throughput | Ordinary | 380.2 | 346.7 | 8.83% |
| Metal throughput | Checkpointed | 458.2 | 422.4 | 7.81% |

Metal improves in each paired fork; the raw evidence retains fork medians and
sample distributions. CPU differences are small and do not support a speedup
claim. These are single-machine, two-fork measurements without confidence
intervals or a cross-workload guarantee. Accuracy-mode names do not imply a speed
ranking, and training updates are not inference decode tokens/s.

## Transfers, allocations and memory

All eight provider/policy diagnostic pairs show:

- **372 → 15** logical downloads, a 96.0% reduction in call count.
- **1,264 bytes → 1,264 bytes** transferred logically. The improvement targets
  coordination/readback latency rather than transfer bandwidth.
- Unchanged 240 finite kernels, 240 `ALL` reductions, 120 norms, 120 parameter
  updates and 1,912/2,692 ordinary/checkpointed matrix multiplications.
- Three additional concatenations and logical tensor allocations:
  **8,096 → 8,099** ordinary and **10,406 → 10,409** checkpointed, totaling
  720 additional cumulative logical payload bytes per update.

Observed live tensor peak is unchanged on CPU and exact Metal. Throughput Metal
differs by less than 0.15 MiB between implementations. Sampled native used-byte
high water differs by at most 0.4 MiB; reserved pools remain identical within
every matched policy. Recomputation retains its roughly 11% total live-payload
peak reduction. This batch establishes no additional memory-capacity benefit.

Logical tensor payload excludes Java objects, provider padding and backend
scratch. Native observations occur at public backend boundaries, may miss
internal transients and are not driver-wide peaks. Small asynchronous peak
differences should not be interpreted as memory optimizations.

## Correctness, tests and provenance

All eight real-model cases pass frozen-base/no-gradient checks, first/final
adapter/gradient/optimizer comparisons, adapter reload/CPU portability,
merge/unmerge and byte-identical interrupted resume. Every final full checkpoint
also matches its original implementation's hash, including throughput mode.
Independent PyTorch checks all 1,572,864 logits and 230,400 unclipped adapter
gradients under the original bounds; its results match the prior qualification.
PyTorch remains verification-only.

Both complete scalar/Metal and SIMD/Metal reactor configurations pass **456
tests**, with no failures, errors or skips. **32 Python tests** and all external
Maven/JPMS consumers pass. New regressions cover ordered norms across contexts,
tied/frozen/missing leaves, empty/large batches, overflow, late NaN/Infinity,
gradient mutation after clipping, rejection in the last batch without partial
updates, and cleanup after allocation or asynchronous failures. Existing tests
retain accumulation-tail and checkpoint/resume coverage.

Candidate code is clean source `0ce57fd9da31c608f6de458f3332707e86651881`.
The original Java baseline is `45abdb8ee5380fb60cab8f60fae2cab592932b2a`, previously
measured by clean driver `091ccb152376dea79a982d4e2ea33bb822af7da5`. Preserved
artifact/class hashes and original source provenance are recorded separately.
The [reproduction guide](pretrained-fine-tuning.md) documents snapshot and paired
comparison commands.

Committed evidence includes [validation and paired comparisons](evidence/gradient-readback-batching-2026-11-28/validation.json),
[raw summary](evidence/gradient-readback-batching-2026-11-28/summary.json),
per-worker reports, commands, logs, test summaries and a file checksum manifest.
Model weights, adapters, full checkpoints, reference FP32 payloads and archived
jars remain outside Git. The preserved RC1 ZIP retains SHA-256
`b6ff7f92a29cc9b95d1ead9b0e3e91011dd1142588cf539655cc7b2aac8e3df5`.

## Next batch and remaining boundaries

[Allocation/submission reuse](training-optimization-next.md) is next: profile the
remaining 8,099/10,409 logical allocation requests and preserve ownership,
completion, cancellation and recomputation memory limits. No such optimization
is included in this batch.

The fixture qualifies the adaptation pipeline rather than general model quality.
Full-parameter real-model training, large corpora, long context, QLoRA, mixed
precision, Vulkan and distributed execution retain separate qualification. The
longer Q4_0/FP16 inference gate remains open; its bounds and production kernels
are unchanged, and no final release is published by this work.
