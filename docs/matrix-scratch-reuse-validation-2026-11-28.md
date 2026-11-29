# Batched matrix scratch reuse — 2026-11-28

Throughput batched matrix multiplication now reuses at most three zero-offset
scratch buffers within one logical call. On the fixed SmolLM2 LoRA workload,
matrix-related device allocation requests fall **87.5%**; total device allocation
requests fall **35.7% normally** and **36.3% with checkpointing**. Every final
provider/policy checkpoint still matches the prior implementation byte for byte.

Timing differences are small: throughput medians fall about **1.3%/1.7%** in this
run. The strongest result is the reduction in allocation requests, with unchanged
numerical kernels, copies, submissions and memory policy.

## Profile and implementation

Untimed device-interface counters identified 8,474 queue submissions and 21,051
allocation requests per ordinary throughput update, including 8,592 allocation
requests inside matrix multiplication. These differ from the 8,099 logical tensor
allocations: private backend scratch and upstream primitive storage are additional
requests. Existing DynamisGPU arenas already manage physical storage pooling.

The old adapter allocated separate left/right/output buffers for each nonzero
batch offset. The new `GpuGemmScratch` lazily allocates one buffer per role:
`[M,K]`, `[K,N]` and `[M,N]`. Each slice's inputs are copied before its GEMM, and
the result is copied to its destination before scratch is overwritten. All
commands retain their original order. Offset-zero inputs bypass packing; empty
batches and zero inner dimensions need no workspace.

Recording handles close at the end of the logical matrix call. Upstream commands
and recordings retain native storage until execution completes or recording
aborts. There is no cross-call cache, new submission grouping, numerical kernel,
float atomic, public API or dependency change. Exact mode uses its existing GEMM
path without this workspace.

## Measured allocation requests

Both implementations use Java 25.0.4, Apple M4 Max, Vectrix 4.1.0 and
DynamisGPU 1.14.1. The [original qualification recipe](pretrained-fine-tuning.md)
is unchanged: all 30 SmolLM2-135M blocks, full 49,152-token vocabulary, FP32
execution, 134,515,008 frozen base values and 230,400 trainable query/value LoRA
values. Eight updates use rank 4, alpha 8, dropout .05, AdamW, clipping and
accumulation 2. The tiny response-only fixture supervises four targets while
processing 64 padded input slots per update.

| Throughput policy | Matrix allocation requests, before → after | All device allocation requests, before → after | Requested bytes, before → after |
|---|---:|---:|---:|
| Ordinary | 8,592 → 1,074 | 21,051 → 13,533 | 604,599,864 → 553,276,984 |
| Two-block checkpointing | 11,472 → 1,434 | 27,681 → 17,643 | 775,857,864 → 707,331,784 |

That removes 7,518/10,038 device allocation requests and 48.95/65.35 MiB of
cumulative requested payload per update. These are API requests through the
supplied device interfaces, not physical driver allocations, live memory or
runtime-internal calls that bypass those interfaces. Data movement is unchanged:
ordinary throughput still issues 7,466 copy calls and 17,054 dispatch calls.

Logical tensor allocations remain 8,099/10,409; downloads remain 15, totaling
1,264 logical bytes. Queue submissions and encoder creation remain unchanged in
every matched policy. Exact-mode device allocation counts are unchanged.

## Matched update timing

Two fresh timing JVMs per implementation/provider/policy each run three warmup
and five measured updates: **32 workers and 160 samples total**. Pair order
reverses in the second fork. Sixteen separate diagnostic workers measure one
untimed update after warmup. Both sides use identical consumer classes, data,
initialization and CPU oracle; GPU module paths exclude the CPU backend.

Timing includes the complete Trainer update and completion. Loading, evaluation,
persistence, fingerprinting and reference snapshots are excluded. Medians below
combine 10 samples per implementation/provider/policy.

| Provider | Ordinary before → after, ms | Checkpointed before → after, ms |
|---|---:|---:|
| CPU scalar | 5,912.5 → 5,892.9 | 7,986.2 → 8,002.7 |
| CPU SIMD | 1,697.4 → 1,705.3 | 2,143.1 → 2,136.6 |
| Metal exact | 253.1 → 249.9 | 342.3 → 324.2 |
| Metal throughput | 346.1 → 341.7 | 421.4 → 414.3 |

Throughput mode improves in each paired fork, but the overall 1–2% differences
are small. Control variability limits attribution: ordinary exact mode changes
269.7→235.5 ms in fork 0 and 237.3→262.8 ms in fork 1 despite unchanged allocation
counts. No exact-mode or CPU speedup is claimed from scratch reuse. These two-fork,
single-machine measurements provide no confidence interval or broader performance
guarantee; allocation reduction does not translate proportionally into step speed.

## Memory and correctness

Observed logical tensor peaks are unchanged on CPU and exact Metal. Throughput
peaks differ by less than 0.1 MiB; reserved native pool memory remains identical
within every policy. Native used-byte observations show no material capacity
improvement. Recomputation retains its roughly 11% total live-payload peak
reduction. There is no new persistent scratch allocation or changed memory limit.

Logical peaks exclude Java objects, provider padding and backend scratch. Native
memory is sampled at public backend boundaries and may miss internal transients;
these observations do not establish driver-wide peaks.

All eight real-model cases pass frozen-base/no-gradient checks, first/final
adapter/gradient/optimizer comparisons, adapter portability, merge/unmerge and
byte-identical interrupted resume. Their final full-checkpoint hashes also match
the previous implementation, including throughput mode. Independent PyTorch
checks all 1,572,864 logits and 230,400 unclipped adapter gradients under unchanged
bounds. PyTorch remains verification-only.

Both full scalar/Metal and SIMD/Metal configurations pass **464 tests**, with no
failures, errors or skips. **32 Python tests** and external Maven/JPMS consumers
pass, including GPU-only training/fine-tuning and recorded inference. Eight new
native tests cover distinct batch weights, tiled decoder shapes, broadcasting,
transposes/strides, empty dimensions, allocation/submission failure cleanup,
timeout retention, capture replay after input mutation, and recording abort.

## Provenance, reproduction and next work

The diagnostic-program baseline is clean source
`3ab7ad4e27a9df111cb4878485f5fb956f7e5bc6`; its numerical implementation is the
previous `0ce57fd9da31c608f6de458f3332707e86651881` code. It was freshly qualified
with the new device counters before preserving its jars/classes. Candidate source
is clean `f20a6ba84bdc71b627ddb8fd9ed3dfc1ca17cdba`. All eight baseline checkpoints
also match the earlier qualification, preserving the original numerical oracle.

Use the [baseline snapshot and comparison commands](pretrained-fine-tuning.md)
to reproduce. Evidence includes [validation and paired results](evidence/matrix-scratch-reuse-2026-11-28/validation.json),
[raw summary](evidence/matrix-scratch-reuse-2026-11-28/summary.json), worker reports,
commands/logs, test summaries and a checksum manifest. Weights, adapters, full
checkpoints, reference FP32 payloads and archived jars remain outside Git. The
preserved RC1 ZIP retains SHA-256
`b6ff7f92a29cc9b95d1ead9b0e3e91011dd1142588cf539655cc7b2aac8e3df5`.

This completes the first call-scoped reuse slice of PERF-01. Broader allocation
and submission work remains open. The [next planned batch](training-optimization-next.md)
measures existing document packing before adding length/token-budget batching
under DATA-02. It needs a separate cohort because the current fixture pads 56.6%
of training input slots.

General adaptation quality, full-parameter real-model training, larger corpora,
long context, QLoRA, mixed precision, Vulkan and distributed execution retain
separate qualification. The longer Q4_0/FP16 inference gate remains open with its
bounds and production kernels unchanged. No final release is published here.
