# GPU Integration Plan

NNJava's GPU support targets Vectrix 5.0.0-alpha.2 and DynamisGPU 2.0.0-alpha.4. Most of what this plan
originally asked of upstream now exists:

- a GPU runtime with pooled memory, command replay, strided views and profiling;
- two GPU kernel libraries;
- training kernels (backward passes, cross-entropy, optimizers) with fixed-order accumulation.

NNJava's work is the adapter: it maps tensors, autograd and modules onto those pieces, and it requests the
[remaining kernels](numerical-coverage.md#upstream-requests) upstream.

## Ownership

DynamisMLKernels owns the neural CPU reference (`dynamis-ml-kernels-cpu`) and the ML GPU kernels
(`dynamis-ml-kernels-gpu`); NNJava owns the adapter that routes framework operations to them. DynamisGPU owns device access, general arithmetic, level-1 BLAS,
reductions, Philox and format conversions. Vectrix supplies the CPU math reference.

## Two GPU modes

A GPU execution context runs in one of two modes, chosen when it is created:

- **Exact:** fixed-order NNJava neural kernels and DynamisGPU arithmetic in reproducible mode. Results equal the CPU backend bit for bit (subnormals aside), so a training run can
  be checked against, or resumed from, a CPU run. FP32 only.
- **Throughput:** `dynamis-ml-kernels-gpu`, falling back to exact twins where no throughput kernel exists.
  Comparisons with the CPU use each kernel's `AccuracyContract`.

Diagnostics report which tier ran each operation. Both modes keep accumulation in fixed orders; NNJava does not
enable float atomics.

## Module boundary

`nnjava-backend-gpu` (one optional module, both modes) depends on:

- **Kernels:** `dynamis-ml-kernels-gpu` for neural operations and `dynamis-gpu-kernels` for shared arithmetic.
- **Runtime:** `org.dynamisengine:dynamis-gpu-api:2.0.0-alpha.4` for devices, buffers, `GpuArena`, `GpuRecording`,
  `GpuSubmission`, `StridedView` and `AccuracyContract`.
- **Backends:** `dynamis-gpu-metal` and `dynamis-gpu-vulkan`, chosen by the application at runtime. The starter does
  not pull them in.

Core, layers, model definitions and CPU consumers never load these. The CPU backend uses Vectrix core math and NNJava CPU kernels.

## Distribution

CI installs the pinned Vectrix and DynamisGPU GitHub release bundles into a fresh Maven repository.
The install script records both versions and verifies their SHA-256 digests before extracting them.
For local builds, use the same script with `MAVEN_REPOSITORY` set to an empty directory.

On the module path, enable native access for the selected GPU backend. On macOS, MoltenVK
also needs a Vulkan loader. The SIMD CPU backend requires `--add-modules jdk.incubator.vector`.

## Compatibility gate status

1. **Artifacts and the CPU migration:** done. On 2026-11-25 the current CPU implementation compiled and passed all 54
   tests, in both the scalar and SIMD configurations, against `vectrix-core` and `vectrix-ml` 4.0.0. The only change
   was the dependency swap. EXEC-01 can land as is.
2. **Kernel coverage:** done; see [numerical coverage](numerical-coverage.md). The P0 gaps for a GPU training step
   are closed by Vectrix 4.1.0 (G-E1, G-E2, G-E3, G-E5) and DynamisGPU 1.14.0 (G-T1 to G-T6), with valid key
   lengths in `AttentionF16`'s fused kernels in 1.14.1 (G-T7).
   Open:
    - GPU convolution and pooling (G-E4, G-T8);
    - mixed-precision training (G-T9).
3. **Storage mapping:** map NNJava's `Buffer` onto `GpuBuffer`s.
    - **Allocation:** the device pools allocations internally (its SPI `MemoryPool`), and `MemoryStats` reports use
      against the residency budget.
    - **Tensor offsets and strides:** become `StridedView`s (rank 4 or less in the kit today).
    - **Per-step temporaries:** live in a `GpuArena`, reset after each step.
    - **Parameters and optimizer state:** live in pooled long-lived buffers.
    - **The 4-rank limit:** a tensor of higher rank is reshaped or made contiguous by the adapter before the call.
4. **Completion:** NNJava's `Completion` wraps DynamisGPU submissions.
    - **Waits:** `GpuSubmission.await(Duration)` and `GpuFence` give bounded waits; polling publishes readbacks.
    - **Timeouts:** a timeout that does not end the operation keeps resources retained.
    - **Closing a context:** drains its submissions first.
    - **Decode loops:** a cached decode step records once and replays through `GpuRecording`.
5. **Capabilities:** preflight a model's operations against the chosen mode, the tier table and the device's
   capability tier (`GpuCapabilities`), and report unsupported components by module path before allocation.
6. **Versions:** `nnjava-bom` pins Vectrix 5.0.0-alpha.2 and DynamisGPU 2.0.0-alpha.4, as tested.

## Implementation and acceptance order

1. **EXEC-01:** the Vectrix 4.0 CPU migration (already verified).
2. **GPU storage:** buffers, typed copies, views, arenas and completion, on Metal, MoltenVK and lavapipe.
3. **Exact mode:** elementwise, GEMM, reductions and neural functions. Forward and backward must equal the CPU
   backend bit for bit; this is the strongest available check of the adapter itself.
4. **Throughput mode:** the same model definitions, compared within each `AccuracyContract`.
5. **Full training steps:** checkpoint and resume across CPU and exact GPU, and cached inference through
   `PagedKvCache` and the GPU `Sampler`, with intermediate state kept on the device.

Hardware runs:

- **Hardware profiles:** they fail when their device is unavailable. Portable CI runs without native initialization.
- **CI:** follow DynamisGPU's setup. It has a lavapipe container job (Linux x86_64 Vulkan in software) and a
  self-hosted Apple GPU runner (native Metal and MoltenVK).
- **Measurements:** report platform coverage as measured, and separate transfer, allocation, submission, execution
  and end-to-end costs; DynamisGPU's profiling already labels each dispatch.

The current [GPU neural-operation adapter](gpu-neural-operations.md) adds neural
functions, sums/norms, batched GEMM and gradient compositions on Metal. The
[tensor adapter](gpu-tensor-operations.md) adds masks, indexing, RoPE and verified
embedding/masked GQA gradients. The [model-inference integration](gpu-model-inference.md)
adds supplied-weight construction/loading and full SmolLM2 device-cache inference
in both Metal modes. [Device sampling](gpu-sampling.md) now runs through the provider
SPI with direct token feedback. The explicit [paged inference policy](gpu-paged-inference.md)
also integrates FP16 K/V pages, fused attention and whole-decoder recording in
throughput mode, including separate SmolLM2 precision acceptance. Shared pools,
prefix sharing and batching remain next. The
[local inference baseline](inference-benchmark-results-2026-11-28.md) now measures
all six CPU/Metal paths with longer references and separate diagnostics.

## History

[dynamisgpu-rework.md](history/dynamisgpu-rework.md) and [dynamisgpu-commission.md](history/dynamisgpu-commission.md)
are the original requests to DynamisGPU, from its 1.0.2 era. They have been delivered and superseded. They assigned
the ML kernels to NNJava, which this plan reverses.
