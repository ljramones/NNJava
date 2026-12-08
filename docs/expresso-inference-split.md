# ExpressoInference split

On 2026-12-08 the standalone GGUF Metal inference engine moved out of this repository into its own product. NNJava keeps its history, coordinates and framework APIs.

| Item | Before | After |
|---|---|---|
| Engine source | `nnjava-gguf-metal/` in this repository (outside the reactor and BOM) | [ExpressoInference](https://github.com/ljramones/ExpressoInference) repository root |
| Engine coordinate | `org.dynamisengine:nnjava-gguf-metal:0.1.0-SNAPSHOT` | `org.dynamisengine:expresso-inference:0.1.0-SNAPSHOT` |
| Engine automatic module | `org.dynamisengine.nn.gguf.metal` | `org.dynamisengine.expresso.inference` |
| Engine package | `org.dynamisengine.nn.inference.llama31metal` | unchanged |
| Engine GPU kernels | `nnjava-gpu-primitives` and `nnjava-cpu-kernels` on DynamisGPU 2.0.0-alpha.4 | DynamisGPU 1.17.1 release (`dynamis-gpu-primitives`) |
| NNJava framework artifacts | `org.dynamisengine:nnjava-*` 0.1.0-SNAPSHOT | unchanged |
| NNJava-to-engine adapter | none | `org.dynamisengine:nnjava-bridge` ([NNJavaBridge](https://github.com/ljramones/NNJavaBridge)) |

## Which engine moved

ExpressoInference ships the engine from branch `perf/step24` at `b1a4c5c512ccd947707b00b7e9965d46646bf3ca`. That version carries the Step 17–24 work: fixed-dispatch projections, batched RoPE, multi-session forks and batched private questions. It was measured and qualified on DynamisGPU `102dea77`, and re-qualified on the public 1.17.1 release with byte-identical 4K logits.

The copy removed here is the older Step 12 engine, which `main` had ported onto `nnjava-gpu-primitives` (since moved to DynamisMLKernels). Callers of either copy use the same Java package and API.

The unmerged `perf/*` and `research/*` branches still contain `nnjava-gguf-metal/`. When they are merged, delete that directory again and depend on `expresso-inference` instead; the Java imports stay the same.

## What stays here

Tensors, autodiff, layers, transformer construction and training, LoRA, data pipelines, framework tokenizers and fluent builders all stay. So do the tensor-based GGUF reader in `nnjava-formats`, `GgufLlamaCheckpoint`, generation sessions, `nnjava-inference`, the CPU and GPU kernel modules (moved later the same day to [DynamisMLKernels](dynamis-ml-kernels.md)), and both backends. None of these modules depended on the engine module. The reactor, BOM and release artifact list are otherwise unchanged; CI no longer builds the engine module.
