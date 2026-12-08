# Kernels moved to DynamisMLKernels

On 2026-12-08 NNJava's CPU and GPU neural kernel modules moved, with their history, to
[DynamisMLKernels](https://github.com/ljramones/DynamisMLKernels). NNJava and the ExpressoInference engine both depend on
them; neither depends on the other.

| Before (NNJava module) | After (DynamisMLKernels artifact) | JPMS module and package |
|---|---|---|
| `org.dynamisengine:nnjava-cpu-kernels` | `org.dynamisengine:dynamis-ml-kernels-cpu` | `org.dynamisengine.nn.cpu` (unchanged) |
| `org.dynamisengine:nnjava-gpu-primitives` | `org.dynamisengine:dynamis-ml-kernels-gpu` | `org.dynamisengine.nn.gpu.primitives` (unchanged) |

Java imports and `requires` clauses stay the same; only Maven coordinates change. `nnjava-bom` manages the kernel
version (`dynamismlkernels.version`), so BOM users need no change. The GPU backend reports kernel-tier selections as
`dynamis-ml-kernels-gpu` instead of `nnjava-gpu-primitives` (`GpuBackend.executedTiers()`).

These moved with the modules: the kernel docs (`primitives.md`, `cpu-kernels.md`), the shader build
(`tools/build_gpu_shaders.py`), the fixed-order conformance tools and baseline (`tools/check_fixed_conformance.py`,
`tools/check_primitive_reports.py`, `tools/fixed-gpu-baseline.json`), and the GGML oracle and Step 5 baseline
scripts. The kernels' Metal, MoltenVK and lavapipe conformance, including the attention timing gates, now runs in
DynamisMLKernels CI. NNJava's hardware CI keeps the adapter suites.

DynamisMLKernels 0.1.0 is published as a GitHub release bundle
([v0.1.0](https://github.com/ljramones/DynamisMLKernels/releases/tag/v0.1.0)); CI installs it by SHA-256 in
`.github/scripts/install-bundles.sh`, with Vectrix 5.0.0 and DynamisGPU 2.0.0.
