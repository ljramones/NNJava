# NNJava

A Java 25 library for constructing, training, and executing neural networks and
transformers. The CPU implementation uses your Vectrix library for numerical
kernels. Applications choose their architectures, weights, vocabulary, data, and
training recipes in separate projects. Fluent NN/causal-model definitions and CPU
cache sessions, fluent training, token generation, and optional byte-level BPE
are implemented, alongside general GGUF/safetensors readers, explicit weight mappings,
and GPT-2/selected ByteLevel tokenizer-file loading. An optional Llama adapter now
runs SmolLM2-135M against independent tokenizer/logit references on scalar/SIMD CPU
and both native Metal GPU modes, including cached generation. CPU corpus
pretraining now includes packed documents, token-normalized accumulation, held-out
perplexity and exact resume. FP32 packed-transformer training now also runs on
native Metal in both GPU modes. Response-masked SFT, alias-aware freezing and FP32
LoRA with adapter persistence/merge and exact training resume are implemented on
CPU and Metal. FP32 activation checkpointing adds recomputed decoder segments and
state-safe module regions. Mixed precision and optimized serving remain on the roadmap. A separate experimental GGUF/Metal path is described below.

The current completion target is [LLM inference v1](docs/inference-v1.md).
[Q4_0 GGUF inference](docs/quantized-inference.md) now uses frozen GPU weights
through the existing decoder and generation APIs. The optional
[`nnjava-inference` text workflow](docs/text-inference.md) combines local loading,
tokenizer checks, streaming, stops and cancellation.
[Memory plans and limits](docs/inference-memory.md) add explicit weight/cache/logit
budgets and per-tensor allocation guards.
[Candidate packaging](docs/release-guide.md) adds coordinated Maven artifacts,
sources/Javadocs, integrity checks and fresh-repository consumers. Final publication
remains gated by the documented precision acceptance requirement.

## Build and run

Requirements: JDK 25+, Maven, and Vectrix available through Maven.

```sh
mvn clean verify                              # CPU correctness and integration tests
mvn -Psimd test                               # Vectrix SIMD configuration
mvn install                                   # Install modules, CPU starter, and BOM
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=--list
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=linear-regression
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=mlp-xor
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=causal-lm
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=lm-pretraining
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=sft
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=lora
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=selected-readout
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=activation-checkpointing
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=autoencoder
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=cnn
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=rnn
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=lstm
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=gru
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=text-generation
mvn -f examples/pom.xml verify                 # Independent training and inference consumers
python3 tools/verify_module_consumers.py       # Model-only consumer on the module path
```

CPU starter: `org.dynamisengine:nnjava:0.2.0-SNAPSHOT`. The previous
`neuralnetworks` coordinate remains a compatibility starter. Use `nnjava-bom` to
select capability modules. Packages live under `org.dynamisengine.nn`; sources use
standard Maven layouts inside each module. See the [module migration guide](docs/module-migration.md)
for JPMS names, experimental import changes, and model-only consumption.

The build pins **Vectrix 5.0.0** for CPU math and **DynamisGPU 2.1.0** for general GPU kernels and device access. The CPU and GPU neural kernels come from
[DynamisMLKernels](https://github.com/ljramones/DynamisMLKernels) (`dynamis-ml-kernels-cpu`, `dynamis-ml-kernels-gpu`),
which NNJava shares with ExpressoInference; see the [kernel move](docs/dynamis-ml-kernels.md). CI verifies every upstream
release bundle by SHA-256.

The framework is a Maven reactor with explicit JPMS production modules, an
examples module, integration tests, and optional benchmarks/GPU adapters. The
[roadmap](docs/roadmap.md), [module design](docs/modules.md),
[fluent builder proposal](docs/fluent-builders.md), and
[examples catalog](docs/examples.md) describe implemented and planned capabilities.

## Implemented CPU support

| Area | Components |
| --- | --- |
| Tensors | FP32/INT32/BOOL plus FP16/BF16 raw storage, checked shapes, views, positive-step slices, permutation, broadcasting, gather/scatter, concatenation, and casts. |
| Mathematics | Elementwise functions, masks/selection, total/axis reductions, vector norms, and broadcast batched Vectrix GEMM. |
| Differentiation | First-order reverse mode, shared-input accumulation, broadcast/index gradients, saved-storage mutation checks, and explicit lifetime handling. |
| Fluent construction | Immutable sequential/Linear and causal-decoder definitions, versioned definition files, named components, inferred sample shapes, reproducible seeds, and pre-allocation validation. |
| Networks | Recursive modules, Linear, grouped/depthwise Conv2d, pooling, RNN/LSTM/GRU cells and sequences, explicit recurrent state/masks, activations, embeddings, dropout, norms, residuals, and tied weights. |
| Training | Fluent Trainer/optimizer/loader APIs, MSE/cross-entropy, SGD/AdamW, groups/schedules, clipping, weighted evaluation, callbacks, stopping/cancellation, deterministic batching, packed token corpora, token-weighted accumulation, perplexity, response loss masks, parameter freezing and FP32 LoRA. |
| Persistence | Named state, aliases, module configuration/modes, optimizer slots/counters, random counters, loader metadata, CRC validation, and atomic replacement. |
| Pretrained IO | Independent mapped GGUF v3/safetensors readers, checked local shard indexes, explicit weight names/transposes/ties, bounded tensor staging, and optional F16/BF16 storage expansion. |
| Transformers | Configurable multi-layer causal decoders, MHA/MQA/GQA, masks/RoPE, feed-forward variants, norms/tied readouts, and independent prefill/decode cache sessions. |
| Generation | Token-based single-sequence generation, Vectrix host sampling, top-k/top-p, penalties, stops, streaming, cancellation, and processed log probabilities. |
| Optional text | Independent tokenizer SPI, complete byte alphabet/BPE, GPT-2 files and a checked Hugging Face ByteLevel subset, special-token metadata, and incremental UTF-8 decoding. An optional BurrToken 2.0.0 provider gives the same IDs for the pinned SmolLM2-135M profile. |

Tests include independent numerical references, gradient checks, nonlinear XOR
training, caller-defined transformer training, exact checkpoint resume, cached
attention parity, and a deferred backend for ordering/failure cleanup.

## Fluent model construction

See the [implemented NN/LM builder guide](docs/model-builders.md) for reusable
definitions, layer settings, definition/weight save-load, and cache sessions.
The [training guide](docs/training-guide.md) covers Trainer configuration, data,
evaluation, callbacks, and reproducible mid-epoch checkpoint resume. Explicit
training loops remain supported. [Sequence batching](docs/sequence-batching.md)
adds context-preserving packing, dynamic padding, seeded length buckets and
token budgets with reproducible variable-batch resume.
For sparse supervision, [selected-position readout](docs/selected-position-readout.md)
adds compact target fields and vocabulary projection while retaining full decoder
context. [CPU/Metal results](docs/selected-readout-validation-2026-11-28.md) include
real-model LoRA and a fully supervised overhead control.
The [LM pretraining guide](docs/lm-training.md)
covers file-backed corpora, document masks/positions and optimizer-window resume.
The [fine-tuning guide](docs/fine-tuning.md) covers selected-parameter SFT, LoRA
builders, adapter-only files, full resume and merge/session rules.
[Activation checkpointing](docs/activation-checkpointing.md) adds explicit decoder
segment policies, reusable module regions and dropout-safe backward recomputation.
The [real-model LoRA qualification guide](docs/pretrained-fine-tuning.md) covers the
standalone SmolLM2 training consumer, independent gradient reference, full resume
and isolated training/memory measurements.
The [measured results](docs/pretrained-fine-tuning-validation-2026-11-28.md) and
[next optimization priorities](docs/training-optimization-next.md) record the
bounded real-model qualification and the next training batches.
[Readback batching](docs/gradient-readback-batching-validation-2026-11-28.md) now
reduces update downloads 372→15 and ordinary exact/throughput Metal time by
14.6%/8.8% in matched comparisons, preserving original training checkpoints.
[Call-scoped throughput GEMM scratch reuse](docs/matrix-scratch-reuse-validation-2026-11-28.md)
reduces device allocation requests 35.7%/36.3% for ordinary/checkpointed LoRA
updates, with unchanged checkpoints and reserved native memory; timing differences
are small.
The [CNN guide](docs/cnn-guide.md) covers convolution/pooling geometry, gradients,
fluent builders, and the runnable image-classification example.
The [recurrent guide](docs/recurrent-guide.md) covers RNN/LSTM/GRU construction,
masked sequences, carried state, full/truncated backpropagation, and recall examples.
The [generation/tokenizer guide](docs/generation-guide.md) covers token sampling,
streaming text, reusable settings, dependency isolation, and remaining format support.
The [pretrained loading guide](docs/pretrained-loading.md) covers container ownership,
weight mappings, tokenizer assets, and supported format boundaries.
The [real pretrained-model guide](docs/pretrained-model-validation.md) covers the optional
Llama adapter, pinned SmolLM2 assets, reference generation and CPU acceptance evidence.

## Compose a network

```java
try (var context = ExecutionContext.cpu();
        var model = new Sequential(context,
                new Linear(context, 2, 8, 11), Activation.tanh(context),
                new Linear(context, 8, 2, 12));
        var optimizer = new AdamW(model.namedParameters(), 0.03f);
        var x = context.tensor(new float[] {0,0, 0,1, 1,0, 1,1}, Shape.of(4, 2));
        var labels = context.tensor(new int[] {0, 1, 1, 0}, Shape.of(4))) {
    for (int step = 0; step < 250; step++) {
        optimizer.zeroGrad();
        try (var tape = context.gradientTape();
                var logits = model.forward(x);
                var loss = Losses.crossEntropy(logits, labels)) {
            tape.backward(loss);
        }
        optimizer.step();
    }
}
```

See the [complete standalone consumer](examples/consumer/src/main/java/example/LibraryConsumer.java)
for public imports and a transformer assembled outside the library's source tree.
`AbstractModule` supplies custom module registration and ownership. Each returned
tensor is an owned handle; close it or retain another handle explicitly. Contexts
are thread-confined, and inference mode is independent of gradient recording.

## Benchmarks and CI

The [real-model benchmark guide](docs/inference-benchmarks.md) covers isolated
CPU/Metal comparisons, longer-prompt reference checks, repeated samples and
separate allocation, transfer and memory diagnostics.
The [2026-11-28 results](docs/inference-benchmark-results-2026-11-28.md) record the
six-path comparison, a broadcast-packing fix and the measured replay tradeoffs.
The [Q4_0 measurements](docs/quantized-benchmark-results-2026-11-28.md) compare
quantized and floating weights with independent references and memory diagnostics.

```sh
mvn -Pbenchmarks -DskipTests package
java -jar nnjava-benchmarks/target/benchmarks.jar CoreBenchmark -prof gc
```

JMH measures public-API execution/readback and training-step cost, including
allocation. Initial measurements and their limits belong in
[CPU verification evidence](docs/cpu-verification.md). CPU CI installs the published Vectrix bundle, checks scalar/SIMD execution, and
runs standalone consumers. Portable GPU CI compiles the optional adapter against
the published DynamisGPU bundle and checks completion contracts. Hosted CI results are separate from local verification.

## GPU integration status

The optional GPU foundation has two modes:
- **Exact:** fixed-order GPU twins of the CPU kernels, bit-identical to the CPU.
- **Throughput:** DynamisGPU's primitives, with published accuracy contracts.

Both run on DynamisGPU's runtime (Metal and Vulkan). NNJava owns tensor/model
semantics and the adapters. Typed storage, FP32 arithmetic/broadcasts, batched GEMM,
activations, softmax, normalization, sums/norms, dropout and their supported gradients
have been exercised locally on Metal in both modes. Masks/comparisons, word casts,
general gather/scatter, concat/slice gradients, max/argmax and RoPE now support
embedding and masked grouped-query attention compositions with gradients.
Explicit zero-initialized construction supports supplied-weight dense networks and
causal decoders. Full SmolLM2 FP32 inference and device-cache generation pass in both
Metal modes. [FP32 packed-transformer Trainer steps](docs/gpu-training.md) now
include cross-entropy, stateful optimizers, accumulation, clipping and exact resume.
[Measured training baselines](docs/gpu-training-validation-2026-11-28.md) cover two
fixture sizes; larger model/corpus training and Vulkan remain unverified here. See the [implemented capability limits](docs/module-migration.md#initial-gpu-capabilities).
The [GPU neural-operation guide](docs/gpu-neural-operations.md) covers exact/throughput
selection, layout handling, gradient checks and remaining model-execution gates.
The [GPU tensor-operation guide](docs/gpu-tensor-operations.md) documents indexing,
mask semantics, rotary positions and data-dependent error handling.
The [GPU model-inference guide](docs/gpu-model-inference.md) covers construction,
checkpoint loading, cached decoding and real-model reference results.
The [GPU sampling guide](docs/gpu-sampling.md) adds explicit device sampling and
direct token feedback, verified without logit downloads in both Metal modes.
The [paged inference guide](docs/gpu-paged-inference.md) adds an opt-in throughput
policy for FP16 KV pages, fused attention and whole-decoder command replay, with
separate SmolLM2 accuracy acceptance. Default sessions remain FP32.

```sh
mvn -Pgpu,metal clean install
mvn -f examples/pom.xml -Pgpu verify
python3 tools/verify_module_consumers.py --gpu-metal
```

The [integration plan](docs/gpu-integration.md) records
ownership, distribution and the remaining gates, and
[numerical coverage](docs/numerical-coverage.md) maps every operation to its
kernels and lists the upstream requests. CPU users have no native GPU dependencies.

The standalone Llama 3.1 8B Q4_K_M Metal inference engine that used to live in
`nnjava-gguf-metal/` is now its own product,
[ExpressoInference](https://github.com/ljramones/ExpressoInference)
(`org.dynamisengine:expresso-inference`). It runs on the public
DynamisGPU 2.1.0 and DynamisMLKernels 0.2.0 releases and needs no NNJava artifact; NNJava does not
depend on it. The optional
[NNJavaBridge](https://github.com/ljramones/NNJavaBridge) adapter translates
NNJava model configuration, weight names and tokenizer information for the
engine. See [the split notes](docs/expresso-inference-split.md) for the old and
new coordinates.

## Plans and guides

- [CPU API guide](docs/cpu-guide.md)
- [Implemented NN/LM builders and cache sessions](docs/model-builders.md)
- [Fluent Trainer, evaluation, and checkpoint resume](docs/training-guide.md)
- [Corpus LM pretraining, packing, and gradient accumulation](docs/lm-training.md)
- [FP32 GPU transformer training and benchmark](docs/gpu-training.md)
- [Convolution, pooling, and CNN examples](docs/cnn-guide.md)
- [RNN, LSTM, GRU, and recurrent state](docs/recurrent-guide.md)
- [Generation and optional byte-level tokenizers](docs/generation-guide.md)
- [Optional BurrToken tokenizer provider](docs/burrtoken-provider.md)
- [Implemented module migration and GPU foundation](docs/module-migration.md)
- [Implementation roadmap and status](docs/roadmap.md)
- [LLM capabilities and delivery milestones](docs/llm-roadmap.md)
- [Multi-module design](docs/modules.md)
- [Fluent builder proposal](docs/fluent-builders.md)
- [Classical architecture examples](docs/examples.md)
- [Framework architecture](docs/architecture.md)
- [Tensor and backend contract](docs/backend-contract.md)
- [GPU integration plan](docs/gpu-integration.md)
- [Numerical coverage and upstream requests](docs/numerical-coverage.md)
- [Design review of 2026-11-25](docs/design-review-2026-11-25.md)
- History: the original [DynamisGPU rework plan](docs/history/dynamisgpu-rework.md)
  and [execution commission](docs/history/dynamisgpu-commission.md)

Branched builders and broader
architecture examples remain planned in the roadmap. Mixed precision,
nested/higher-order differentiation, graph retention, distributed execution, and
further performance work remain later extensions. A production LLM and its
application behavior belong in the downstream model repository.


### Shared Apple GPU timings

The inference, training and finetuning benchmark drivers hold `/tmp/dynamis-gpu-benchmark.lock` for runs
that include Metal. For local native runs set `DYNAMISGPU_TOOLS` to the DynamisGPU checkout's `scripts` directory. CI checks out the shared implementation at the reusable workflow revision. This serializes measurements with DynamisGPU on the shared M4 Max. CPU-only runs can proceed independently.
