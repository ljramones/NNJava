# FP32 GPU transformer training

The optional GPU adapter supports complete packed causal-transformer `Trainer`
steps on **Vectrix 4.1.0 / DynamisGPU 1.14.1**. Native Metal validation covers both
exact and throughput modes, token-weighted accumulation, clipping, scheduled
AdamW, gradients, parameter updates and reproducible checkpoint resume. These are
FP32 training paths; quantized weights and FP16 paged inference are independent.

## Numerical selection

| Capability | Exact mode | Throughput mode |
| --- | --- | --- |
| Cross-entropy forward/backward | Vectrix `GpuLoss` plus device masking/scaling | DynamisGPU `CrossEntropy` plus device masking/scaling |
| Loss mean/sum | Scale each row, then CPU-order serial fold on device | Scale each row, then fixed-tree device reduction |
| SGD, momentum, Nesterov | Vectrix `GpuOptim`, including CPU fused arithmetic | DynamisGPU `Optimizer`, separately rounded arithmetic |
| AdamW parameters/moments | Vectrix `GpuOptim` | DynamisGPU `Optimizer` |
| Accumulation/clipping | Existing public gradient operations and global-norm policy | Same API, with selected reduction contracts |

Both loss paths support NONE/SUM/MEAN, arbitrary ignore indices, noncontiguous
inputs and upstream gradients. Ignored loss/gradient rows are exactly positive
zero, even with nonfinite ignored inputs/seeds. Valid counts and normalization
stay on the device inside the loss adapter. Invalid nonignored targets fail via
GPU `KERNEL_ERROR`, including `-1` when another ignore index was selected. A failed
execution context must be closed and recreated.

Loss supports vocabulary widths 1–262,144 and at most 16,777,216 logical rows.
The row limit keeps counts of FP32 zero/one flags exact. Empty and all-ignored
reductions return zero. Exact serial reduction can require many dispatches.
Optimizer parameters/state remain FP32; runtime copies handle nonzero offsets and
strided gradients without CPU numerical execution. No float atomics or NNJava
shaders are introduced.

`GpuBackend.accuracyContracts()` describes loss kernels/compositions;
`optimizerAccuracyContracts()` and `optimizerTiers()` describe stateful updates.
Throughput optimizer exactness refers to DynamisGPU's published Java references,
which use different rounding from Vectrix's fused CPU optimizer. It does not mean
CPU-identical updates. Model comparisons retain a separately stated acceptance
gate; primitive bounds do not establish whole-model error guarantees. Exact mode
retains upstream subnormal/flush-to-zero limitations.

## Construct and train

Use the same [corpus/packing and fluent Trainer API](lm-training.md), with a GPU
context and explicitly supplied initial weights:

```java
try (var context = ExecutionContext.open(providerId, deviceId);
     var model = definition.build(context, ParameterInitialization.ZEROS)) {
    StateArchive.read(weightsPath).restoreModel(model);
    // Bind tokens, document mask and explicit positions with Trainer.forward(...).
    // Train, evaluate, checkpoint and resume through the usual public APIs.
}
```

GPU normal random initialization remains unsupported. Load a model/checkpoint or
supply application-owned initialization explicitly. The standalone
[GPU training consumer](../examples/gpu-training-consumer/src/main/java/example/GpuTrainingConsumer.java)
supplies deterministic fixture weights, learns a token corpus, and checks
byte-identical resume with the CPU backend absent from its module path. The GPU
adapter acquires no production dependency on the training module.

Training is host-orchestrated: corpus packing/mask construction, objective target
counts, explicit model-position validation, metrics and finite-check scalars
cross the host boundary. Finite flags and per-parameter norms now use compact,
bounded vector readbacks. Global clipping combines those norms in the original
order on the host; its existing overflow-recovery path can read a gradient. Forward/backward,
accumulated gradients, parameters and optimizer moments use the selected GPU
kernels. This is not a captured or fully GPU-resident training loop.

Checkpoints intentionally read model/optimizer tensors for persistence. Exact
resume requires matching data/configuration and the same numerical mode.
Public optimizers reject nonfinite gradients before updating parameters/state.
Pre-update failures and optimizer failures retain the existing Trainer recovery
contract. Hardware tests inject scratch allocation failures and check cleanup.

## Verify and measure

```sh
mvn -Pgpu,benchmarks,metal install
mvn -f examples/pom.xml -Pgpu verify
python3 tools/verify_module_consumers.py --gpu-metal
python3 tools/benchmark_training.py --output target/training-baseline
```

The benchmark runs plain/SIMD CPU and both Metal modes in fresh JVMs, rotating
variant order across forks. Each worker builds an independent CPU execution
reference, checks three initial updates and final gradients/weights/moments, and
checks every step loss. Exact comparisons require matching bits; the bounded
throughput fixture uses `3e-4 * max(1, abs(reference))`, fixed before measurement.
Reference setup and snapshots are outside timed execution.

Defaults are a two-block, width-32, vocabulary-64 decoder, sequence length 16,
microbatch size 2 and accumulation 2. It includes GQA, RoPE, SwiGLU, tied readout,
dropout, padding/document masks and unequal valid-token counts. AdamW uses
epsilon `1e-4` in this fixture; the API default remains `1e-8`.

Pass `--checkpoint-blocks N` to both the Python driver and Java worker to group
adjacent blocks for activation recomputation. Zero (the default) disables it.
Workers always validate against an ordinary, uncheckpointed CPU oracle; execution
policy is part of the benchmark cohort.

Timing includes host batch construction, uploads, forward/backward, accumulation,
clipping, metrics, AdamW and synchronization. Separate untimed diagnostic JVMs
record allocations/transfers/observed native memory; diagnostic proxies never run
inside timing workers. Reports retain source identity, artifact hashes, corpus and
initial-weight identity, raw samples and numerical gates. These small-model
measurements do not establish real-model training throughput or driver-wide peak
memory. Vulkan, convolution/pooling, GPU random initialization, mixed precision,
and offloading remain separate qualification work.
[FP32 activation checkpointing](activation-checkpointing.md) now recomputes decoder
segments with dropout/LoRA and exact resume in both Metal modes.
The [matched eight-block comparison](activation-checkpointing-validation-2026-11-28.md)
records 31–32% lower observed peak live tensor payload and the associated runtime
cost; reserved native pool memory stays unchanged.
[FP32 SFT and LoRA](fine-tuning.md) now have separate CPU/Metal gradient, frozen-base,
adapter persistence and exact-resume checks, including a GPU-only JPMS consumer.
They do not add a GPU random initializer or qualify QLoRA.

The [recorded validation and scaling baseline](gpu-training-validation-2026-11-28.md)
includes two fixture sizes, both GPU modes, scalar/SIMD CPU controls, raw reports
and separate memory/transfer diagnostics. The larger fixture reaches about
7,685/6,858 valid tokens/s on exact/throughput Metal; the smaller remains faster
on CPU. These results do not predict real-model training performance. The separate
[pretrained LoRA workflow](pretrained-fine-tuning.md) now measures bounded SmolLM2
adaptation, with its full 49,152-token vocabulary and explicitly declared text
fixture; it preserves separate qualification for full-parameter pretraining.
Its [eight-case validation and measurements](pretrained-fine-tuning-validation-2026-11-28.md)
pass on scalar/SIMD CPU and both Metal modes, with recomputation off/on. Exact
Metal takes a median 308 ms per update; two-block recomputation lowers total
observed live tensor peak by about 11%, with a 17–20% Metal time cost. The
[readback-batching follow-up](gradient-readback-batching-validation-2026-11-28.md)
now cuts downloads 372→15 and ordinary exact/throughput Metal time by 14.6%/8.8%
in matched comparisons, retaining checkpoint hashes and memory policy. The
[matrix-workspace follow-up](matrix-scratch-reuse-validation-2026-11-28.md) now
reuses three call-scoped throughput GEMM buffers, reducing device allocation
requests 35.7%/36.3% with unchanged checkpoints and reserved native memory.
Logical allocation and submission counts remain unchanged; timing differences
are small. [Finite sequence batching](data-efficiency-validation-2026-11-28.md) now adds
context-preserving packing, length buckets, dynamic padding and padded token
budgets. Broader PERF-01 work remains open.

The longer Q4_0/FP16 inference acceptance gate is [closed by tier](q4-fp16-long-tiers-2026-12-08.md).
