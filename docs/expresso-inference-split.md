# ExpressoInference split

On 2026-12-07 the standalone GGUF Metal inference engine moved out of this repository. NNJava keeps its history, coordinates and framework APIs.

| Item | Before | After |
|---|---|---|
| Engine source | `nnjava-gguf-metal/` in this repository (outside the reactor and BOM) | [ExpressoInference](https://github.com/ljramones/ExpressoInference) repository root |
| Engine coordinate | `org.dynamisengine:nnjava-gguf-metal:0.1.0-SNAPSHOT` | `org.dynamisengine:expresso-inference:0.1.0-SNAPSHOT` |
| Engine automatic module | `org.dynamisengine.nn.gguf.metal` | `org.dynamisengine.expresso.inference` |
| Engine package | `org.dynamisengine.nn.inference.llama31metal` | unchanged |
| NNJava framework artifacts | `org.dynamisengine:nnjava-*` 0.1.0-SNAPSHOT | unchanged |
| NNJava-to-engine adapter | none | `org.dynamisengine:nnjava-bridge` ([NNJavaBridge](https://github.com/ljramones/NNJavaBridge)) |

The engine was extracted from branch `perf/step24` at `b1a4c5c512ccd947707b00b7e9965d46646bf3ca`, which carries the Step 17 to Step 24 engine changes. This repository's `main` held the older Step 12 version, which this change removes. The unmerged `perf/*` and `research/*` branches still contain `nnjava-gguf-metal/`. When they are merged, delete that directory again and consume `expresso-inference` instead; the Java imports stay the same.

Unchanged and still owned here: tensors, autodiff, layers, transformer construction and training, LoRA, data pipelines, framework tokenizers, fluent builders, the tensor-based GGUF reader in `nnjava-formats`, `GgufLlamaCheckpoint`, generation sessions in `nnjava-generation`, `nnjava-inference` and the Vectrix GPU backend. None of these modules depended on the engine, and the reactor, BOM and release artifact list are otherwise unchanged.
