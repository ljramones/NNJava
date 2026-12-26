# NNJava Feature Roadmap

NNJava is a Java 25 framework for creating neural networks and language models in
other applications. Its direction is a multi-module library with fluent builders,
reusable model definitions, and explicit execution/training lifecycles. LLM support
covers construction, loading, generation, pretraining, adaptation, and evaluation.
Applications choose their model, weights, vocabulary, data, recipes, and behavior;
the library supplies reusable mechanisms, including optional tokenizers.

This is a living proposal. Feature IDs stay stable as priorities change; new ideas
enter the backlog before they become implementation commitments.

## Current baseline and dependency targets

The modular CPU implementation supplies tensors, indexing, batched
GEMM, first-order autograd, neural functions, recursive modules, optimizers,
checkpoint/resume, data loading, and transformer primitives. The initial 54-test
CPU baseline has expanded through modular, builder, Trainer, and CNN milestones;
dated verification records live in `docs/evidence/`. Standalone consumers verify
the installed public APIs in addition to reactor tests.

The earlier integration baseline used **Vectrix 5.0.0**, **DynamisGPU 2.0.0** and **DynamisMLKernels 0.1.0**.
At the December 26 review, the published [POM](../pom.xml) pins Vectrix 5.0.0, DynamisGPU 2.1.0 and DynamisMLKernels 0.2.1-SNAPSHOT. CI records the [kernel source revision](../.github/scripts/kernels-pin).
[Candidate qualifications and release provenance](research/tokenization.md#dependency-provenance) cover the separate release-based integration. Implemented now:
module/provider extraction, neutral archives, CPU/compatibility starters, BOM,
examples, fluent sequential/Linear construction, versioned model definitions,
configurable causal decoders, CPU prefill/decode sessions, supervised Trainer/data
APIs, grouped/depthwise CNN layers with pooling, and RNN/LSTM/GRU cells, masked
sequences, and explicit state. The optional GPU
adapter supplies storage, FP32 arithmetic, batched GEMM, neural functions,
sum/norm reductions, masks/indexing, RoPE and supported gradients. Explicit supplied-weight
construction, complete FP32 transformer inference and device-cache generation pass
on Metal, including real SmolLM2-135M reference acceptance in both modes.
Explicit provider sampling and tensor-token generation also pass on Metal without
logit downloads. An explicit throughput policy now adds FP16 paged attention and
complete decode replay; see [paged inference](gpu-paged-inference.md).

The [model builder guide](model-builders.md) documents construction, definitions,
training-loop integration, cache lifecycle, and runnable fluent examples.

The earlier [design review](design-review-2026-11-25.md) explains the upstream
contracts. [Module migration](module-migration.md) documents implemented behavior,
experimental import changes, verification commands, and GPU capability limits.
The original 54 CPU tests pass on Vectrix 4.1.0; expanded tests cover isolation,
low-precision storage, legacy checkpoints, and real Metal execution. DynamisGPU
1.15 optimization work is outside the current pinned baseline and is not needed
for this implementation slice.

The next bounded delivery target is [LLM inference v1](inference-v1.md). Its first batch adds
[frozen Q4_0 GGUF inference](quantized-inference.md); the optional [text workflow](text-inference.md) now consolidates loading,
compatibility, streaming and cancellation. The [memory contract](inference-memory.md) now defines and enforces scoped
payload budgets. [Controlled Q4_0 comparisons](quantized-benchmark-results-2026-11-28.md)
now complement the floating baseline. The longer Q4_0/FP16 logit gate is
[closed by tier](q4-fp16-long-tiers-2026-12-08.md) after the
[precision investigation](quantized-precision-investigation-2026-11-28.md) and the
owner's acceptance-policy decision. Production GPU selection is unchanged.
[Candidate release tooling](release-guide.md) now prepares coordinated local
bundles and checks fresh consumers while preserving that final-release gate.
The local [0.1.0-rc1 candidate](release-candidate-validation-2026-11-28.md) now
passes artifact, fresh-repository and pinned real-model qualification.

CPU corpus pretraining and FP32 Metal Transformer Trainer updates are now
implemented. The [training baseline](gpu-training-validation-2026-11-28.md) checks
loss/gradients/weights/moments and measures two fixture sizes against scalar/SIMD
CPU, with independent diagnostic passes. [FP32 SFT and LoRA](fine-tuning.md) now add
response loss masks, alias-aware freezing, adapter persistence/merge and exact
resume, verified on CPU and both native Metal modes. Larger-model training, QLoRA
and mixed precision retain separate milestones. [Activation checkpointing](activation-checkpointing.md)
now recomputes FP32 decoder segments/module regions with module-state replay on
CPU and Metal; the [eight-block measurements](activation-checkpointing-validation-2026-11-28.md)
record the memory/time tradeoff. Larger-workload qualification remains independent.
The [real SmolLM2 LoRA qualification](pretrained-fine-tuning-validation-2026-11-28.md)
now passes on scalar/SIMD CPU and both Metal modes, with checkpointing off/on and
an independent PyTorch reference. Controlled updates reach a median 308 ms on
exact Metal; the tiny response-only fixture does not qualify general model quality
or full-parameter training. [Finite-check/norm batching](gradient-readback-batching-validation-2026-11-28.md)
now reduces downloads 372→15 and ordinary exact/throughput Metal update time by
14.6%/8.8%, preserving original checkpoints and memory policy. The
[call-scoped throughput GEMM reuse](matrix-scratch-reuse-validation-2026-11-28.md)
now reduces ordinary/checkpointed device allocation requests 35.7%/36.3%, with
unchanged checkpoints and reserved memory; timing differences are small. The
[sequence-batching batch](data-efficiency-validation-2026-11-28.md) adds
context-preserving packing, dynamic padding, stable length buckets and padded
token budgets, with per-cohort CPU/Metal qualification. Broader allocation/submission
work remains open. [Readout/IO profiling](readout-and-checkpoint-costs-2026-11-28.md)
now qualifies byte-compatible block checkpoint IO. [Selected-position readout](selected-position-readout.md)
is implemented and [qualified on CPU/Metal](selected-readout-validation-2026-11-28.md),
with opt-in compact targets, unchanged decoder context and a fully supervised
overhead control. Next is the base-bound persistence design; broader memory and
serving policies retain separate acceptance work.

## Repository responsibilities

| Component               | Owns                                                                                                                                                                                                         |
|-------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| NNJava                  | Tensor/model semantics, differentiation, builders, layers, generation, optional tokenization, training/adaptation, evaluation, data contracts, weight formats, persistence, and numerical-provider adapters. |
| Vectrix and vectrix-gpu | CPU mathematics and kernels; exact (bit-identical) GPU twins of them.                                                                                                                                        |
| DynamisGPU              | The GPU runtime, and throughput GPU kernels (`dynamis-gpu-primitives`) with published accuracy contracts.                                                                                                    |
| Consuming application   | Model/weight choices, tokenizer configuration and vocabulary, data, prompt/chat formats, recipes, selection/customization of explicit family adapters, and application behavior.                              |

NNJava reuses both GPU kernel libraries:

- vectrix-gpu for an exact mode;
- DynamisGPU's primitives for a throughput mode.

New numerical requirements become upstream kernel requests (IDs G-E* and G-T* in
[numerical coverage](numerical-coverage.md)), never NNJava shaders.

## Approach and implementation order

| Phase                                  | Features                                                                                                                                                                                 | Depends on                                                                                                       | Completion gate                                                                                                                                                                |
|----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| R0 Public design                       | Module boundaries, model-definition schema, builder conventions, ownership, extension points, and error reporting.                                                                       | Current baseline                                                                                                 | Reviewable NN, transformer, and training API examples with explicit lifecycle rules.                                                                                           |
| R1 Module extraction                   | Acyclic Maven modules, provider discovery, state/persistence separation, integration tests, a first-class examples module, and benchmark isolation.                                      | R0                                                                                                               | Existing behavior/tests and standalone consumer pass through packaged modules; CPU use has no GPU dependency.                                                                  |
| R2 Fluent NN creation                  | Layer builders, sequential definitions, deterministic naming/seeds, shape inference, initialization choices, and the MLP example.                                                        | R1                                                                                                               | Builder-created nonlinear networks match direct composition and produce actionable validation errors.                                                                          |
| R3 Training and persistence ergonomics | Trainer, data/optimizer/schedule builders, callbacks, evaluation, checkpoints, early stopping/cancellation, and autoencoder examples.                                                    | R2                                                                                                               | A normal NN can train, evaluate, save, reload, and resume through the public fluent API.                                                                                       |
| R4 Classical NN families               | CNN/pooling and recurrent primitives, RNN/LSTM/GRU state/sequence APIs, branch/residual builders, and runnable classical examples.                                                       | R2/R3                                                                                                            | CNN, RNN, LSTM, and GRU examples build/train through public APIs with derivative, state, and save/load checks.                                                                 |
| R5 LLM capabilities                    | Configurable transformers; loading/tokenization; generation and paged/batched inference; pretraining, SFT and LoRA; evaluation; later precision, architecture, and objective extensions. | R1/R2; R3 for training; R6 for GPU paths                                                                         | L1-L6 in the dedicated LLM roadmap: real-model inference first, then separately verified training and adaptation, with broader features delivered independently.               |
| R6 Published numerical stack           | EXEC-01 (Vectrix 4.1.0 CPU migration) first and independently; then GPU storage/completion, exact mode on vectrix-gpu, throughput mode on DynamisGPU primitives.                         | CPU migration verifies the published target; GPU adapter needs R1 provider SPI and confirmed operation coverage. | Supported exact-mode compositions match the CPU under the documented subnormal policy; throughput kernels meet their contracts and model-level checks; no hidden CPU fallback. |
| R7 Release and performance             | BOM/starters, compatibility policy, API guides, CI/platform matrix, and measured allocation/throughput improvements.                                                                     | Apply throughout; release after selected scope passes                                                            | A clean consumer resolves a coherent release and its documented examples/checkpoints work.                                                                                     |

R4 and R5 can progress independently once their
prerequisites are met. EXEC-01 comes before GPU dependencies because Vectrix 3.x
and 4.x cannot share a build. The 4.1.0 migration and R1 provider SPI are now
implemented. The first real-model GPU inference milestone is verified on Metal,
including distinct weights, an output head, sampling and growing caches. FP32
packed-transformer training now has its own checked/measured baseline; broader
workloads and precision modes retain separate acceptance.
Neither LLM workstream waits for every classical architecture example. No delivery
dates are assigned until scope and dependencies are confirmed.

## Modules and planned extensions

The initial production boundaries are core, Vectrix CPU backend, NN/layers,
transformer/LM composition, data, model IO, and training. Add the optional GPU
backend (exact and throughput modes) once R1's provider SPI exists. A convenience starter and BOM
make consumption simple. Development modules cover integration tests, examples,
and benchmarks. `nnjava-examples` is a first-class reactor module, with the
[classical architecture catalog](examples.md) covering MLP, CNN, RNN, LSTM, GRU,
autoencoder, residual, and transformer examples.

`nnjava-generation` now supplies token-based inference orchestration and
`nnjava-tokenizers` supplies optional byte-level BPE/text conversion. Neither
requires training; generation accepts token IDs without a tokenizer dependency.
Both modules were introduced with working implementations and isolated consumers.

The [multi-module design](modules.md) defines responsibilities and dependency
arrows, including two necessary cuts: core must stop importing a concrete backend,
and optimizer snapshots/full checkpoints must stop creating training/IO cycles.
Keep tensor/Ops/autograd/runtime together initially because their current coupling
would make an immediate fine-grained split costly.

## Fluent API direction

Builders should make the common path short while retaining lower-level APIs:

- `NeuralNetwork.builder()` composes named layers and infers intermediate shapes.
- `CausalLanguageModel.builder()` composes configurable transformer components.
- Layer and optimizer builders expose advanced options through typed settings.
- `Trainer.builder()` orchestrates training without replacing explicit loops.
- Definitions can be built, inspected, saved, and reused without allocating model
  weights until a context is selected.

The [fluent builder proposal](fluent-builders.md) gives example syntax and
validation/ownership rules. NN and causal-model construction are implemented;
Trainer, optimizer definitions, loader builders, weighted evaluation, callbacks,
stopping, and loop checkpoints are implemented; see the [training guide](training-guide.md).
CNN and recurrent construction are documented in the [CNN guide](cnn-guide.md)
and [recurrent guide](recurrent-guide.md). Initial generation and byte-level BPE
are documented in the [generation guide](generation-guide.md). Branched builders,
additional tokenizer formats, and broader recurrent variants remain extensions.

## LLM capability track

The [LLM roadmap](llm-roadmap.md) makes language-model support a full feature track.
Its order is configurable models (L1), real-model inference (L2), pretraining (L3),
full/LoRA fine-tuning (L4), scale/precision (L5), and broader architectures/objectives (L6). Each milestone has an
observable acceptance task. The first inference run
needs one validated format/tokenizer/model path, not every planned provider.

The generic generation engine, tokenizer interfaces, format readers, adaptation
mechanisms, and evaluation tools belong in this library. Applications retain their
model choices, content, templates, recipes, and product behavior.

### Dynamic tokenization

The [concept](concept/NNJava-Dynamic-Tokenization-Concept.md) explains the training hypothesis and the X15 evidence.
The [architecture](architecture/NNJava-Dynamic-Tokenization-Architecture.md) defines the interfaces between projects.
The [detailed roadmap proposal](roadmap/NNJava-Dynamic-Tokenization-Roadmap.md) gives the evidence and decision criteria for each phase.

NNJava proposes to train a Java completion model that groups recurring subwords in the visible prompt
and predicts ordinary token IDs. The output vocabulary stays fixed. BurrToken owns the grouping algorithm.
NNJava owns the composer, supervision, model weights, position convention and export. The pilot can use
verified plans from a pinned BurrToken research build and run entirely in NNJava.

All phases below are proposed. DT0 requires a separate decision from Larry. The X15a–X15c position counts
motivate the study. Available X15d frozen-model evidence and open questions belong in the DT0 review.
A favorable X15d result is optional.

| Phase | Lead | Prerequisite and exit evidence |
| --- | --- | --- |
| DT0 · Research decision | NNJava | Review the X15 evidence and its limits. Define the workload, resource ceiling, quality criteria and stopping rules before deciding whether to proceed. |
| DT1 · Prompt plan | BurrToken | After DT0, deliver a versioned reference planner and reproducible prompt-only fixtures with exact expansion to base IDs. |
| DT2 · Data and baseline | NNJava | After DT0, pin the ordinary tokenizer and dataset identity. Freeze project-disjoint splits, cuts, labels and masks, and establish a repeatable ordinary model baseline. Runs alongside DT1. |
| DT3 · Composer and training correctness | NNJava | Join DT1 and DT2. Verify causal isolation, label alignment, gradients for repeated groups, packed-example isolation, zero-budget identity and checkpoint resumption. |
| DT4 · Paired pilot | NNJava | After DT3, compare ordinary training, composer-only adaptation, joint training with request-local groups, and joint training with a fixed dictionary. Use matched targets and decide whether to continue. |
| DT5 · Confirmation | NNJava with BurrToken | Advance only after a favorable DT4 decision. Use a pinned producer to plan fresh prompts from held-out projects and confirm quality, cost and the selected policy. |
| DT6 · Model handoff | NNJava | After DT5 confirms a candidate, reload the model, composer and manifest without training state. Deliver the bundle, pinned planner identity and reference plans, positions, vectors and logits to EI. |
| DT7 · EI qualification | ExpressoInference (EI) | First required EI execution. Use DT6 and a compatible BurrToken runtime planner to verify numerical agreement, replay, request isolation and ordinary-path regressions. |
| DT8 · System value and release decision | EI with NNJava and BurrToken | After DT7, measure matched end-to-end cost at accepted quality. Decide supported configurations, release scope and rollback. |
| DT9 · Growing sessions (optional) | BurrToken and EI with NNJava | After DT8 technical evidence, BurrToken T6 and compatible EI Phase 7 prefix reuse, qualify append behavior, edits and KV reuse separately. NNJava owns any retraining. |

For supported distribution, publish and verify the BurrToken planner first. Pin that release in NNJava
and EI, recheck the NNJava export, then qualify EI against the exact distribution candidate. Make the
compatible EI version available before advertising the model. Planner publication, model distribution
and EI adoption each need their own decision. Keep the ordinary model and runtime pins for rollback.

## Coordinated research · 26 December 2026

| Decision | Owner and disposition |
|---|---|
| Numbered experiments and reader behavior | [Step 21 onward](research/history.md). Keep the current reader pending independent confirmation. The Step 37 equal-time result defers the LoopRes port. |
| Dynamic tokenization | [DT0 design review and common-probe amendment](research/tokenization.md). The design awaits a maintainer decision. DT4 is a training comparison. DT7 is the first required EI execution. |
| Nesterov Policy Optimization and fast weights | [Training and adaptation](research/training.md). NPO-0 is a commissioned feasibility review. Deployment adaptation and persistent personalization require separate evidence. |
| LastKV | [LKV-0 through LKV-6 proposal](research/lastkv.md). NNJava owns reference semantics and training, EI owns inference state and chunk boundaries. |
| Engine handoffs | EI owns speculative verification, KVC/KVR, serving and accelerator comparisons. [EI research index](https://github.com/ljramones/ExpressoInference/blob/main/docs/research-log.md#research-index--26-december-2026) |

The [research index](research/README.md) links the design sources, historical evidence and outstanding decisions.

## Feature catalog

Statuses describe individual capabilities, so a working primitive does not imply
its planned builder or orchestration API already exists.

| ID                            | Feature                                                                                               | Current status                                                                                                    | Priority and phase    |
|-------------------------------|-------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|-----------------------|
| MOD-01                        | Module extraction and provider SPI                                                                    | Implemented with JPMS and class-path service registration                                                         | P0 R1                 |
| MOD-02                        | Neutral state contracts and model/training IO split                                                   | Implemented; legacy version-1 archive compatibility tested                                                        | P0 R1                 |
| API-01 | Immutable model definitions and configuration schemas | Implemented schema-1 configuration trees and checked definition files; migrations remain planned | P0 R0/R2 |
| API-02 | Layer and sequential NN builders | Implemented named sequential/Linear builders and built-in layer specifications | P0 R2 |
| API-03                        | Branched graph and residual/merge builders                                                            | Residual primitive exists; graph builder planned                                                                  | P1 R4                 |
| NN-01 | Dense/activation/embedding/dropout/norm layers | Dense/activation/dropout/norm specifications implemented; additional layer facades planned | P0 R2 |
| NN-02                         | Initialization, parameter freezing, and sharing APIs                                                  | Initialization/sharing and alias-aware freezing/trainable selection implemented; broader initializers remain                                                            | P1 R2/R4              |
| NN-03 | Convolution, pooling, and vision-oriented layers | CPU Conv2d (groups/depthwise, rectangular kernels, stride/padding/dilation) and max/average Pool2d implemented; broader vision layers remain extensions | P1 R4 |
| NN-04 | Vanilla RNN, LSTM, and GRU cells/layers with explicit state | Implemented CPU cells and sequence builders, ALL/LAST outputs, lengths, reset/detach, state snapshots, and full/chunked BPTT | P1 R4 |
| TRAIN-01 | Optimizers, groups, schedules, clipping, and losses | CPU primitives and immutable fluent AdamW/SGD settings implemented; advanced groups use factories | P0 R3 |
| TRAIN-02 | Trainer, callbacks, validation, early stopping, cancellation | Implemented supervised CPU orchestration for NN/LM modules with weighted evaluation and cooperative stopping | P1 R3 |
| DATA-01 | Deterministic batching and loader state | Implemented fluent loaders, configuration checks, and reproducible cursor/epoch restore | P0 R3 |
| DATA-02                       | Sequence padding/packing, length-aware batches, stream adapters                                       | Finite corpora, context-preserving packing/masks/positions, dynamic padding, length buckets, padded token budgets and deterministic resume implemented/qualified on CPU/Metal; unbounded streams remain                               | P1 R3/R5 L3           |
| IO-01                         | Definition/model save/load and schema migration                                                       | Definition codec and byte-compatible block model archives implemented/qualified; automatic schema migration remains planned                                                         | P0 R2/R3              |
| IO-02 | Full reproducible training resume | Trainer checkpoints include partial metrics, loop/stopping state and loaders; interrupted/resumed final archives match byte for byte | P0 R3 |
| IO-03 | Extensible external tensor archive codecs | Codec extension points planned; optional explicit family adapters live in pretrained | P2 R5 |
| IO-04 | GGUF container reader: neutral tensor/metadata/quantized-block descriptors | Implemented mapped v3 reader; standard Llama Q4_0 and mixed F32/F16 placement now supported | P1 R5 L2 with EXEC-05 |
| IO-05 | Safetensors and supported sharded weight indexes; bounded loading | Implemented checked mapped files/sibling shard indexes and per-tensor staging | P1 R5 L2 |
| LM-01                         | Configurable attention, gated blocks, masks, norms, residuals, tied weights                           | CPU decoder blocks and configuration builders implemented; further variants planned                                                | P0 R5 L1              |
| LM-02 | Decoder and causal-language-model definitions/builders | Implemented CPU causal-model definition and builder with distinct block weights | P0 R5 L1 |
| LM-03 | Prefill/decode sessions and cache lifecycle | CPU/FP32 Metal sessions, device sampling and opt-in FP16 paged/recorded decoding verified; reset and stale-weight checks retained | P0 R5 L2 |
| LM-04                         | Encoder/encoder-decoder, cross-attention, pooling/readout composition                                 | Planned architecture expansion                                                                                    | P2 R5 L6              |
| LM-05                         | LoRA selection/configuration, adapter save/load, merge/unmerge                                        | Implemented FP32 Linear LoRA, strict targets, adapter-only files and guarded merge/unmerge; small-model and bounded SmolLM2 CPU/Metal qualification, gradients, frozen base and exact resume                                                                 | P1 R5 L4              |
| LM-06                         | Position schemes, rotary scaling, sliding windows, context validation                                 | RoPE/base, explicit packed positions and causal/document masks implemented; scaling/window policies planned                                                 | P1 R5 L1/L5           |
| LM-07 | Greedy/sampled generation, logits processors, stops, streaming, cancellation | Host path implements penalties/processors/log probabilities; explicit device path adds GPU greedy/temperature/top-k/top-p, stops and tensor feedback | P0 R5 L2 |
| LM-08 | Batched/paged inference, prefix sharing, continuous batching, memory limits | Single-sequence paged FP16 inference and page-boundary replay implemented; shared pools, batching and prefix orchestration pending | P1 R5 L2/L5 |
| LM-09 | Tokenizer SPI, incremental decoding, optional BPE/SentencePiece providers | Implemented SPI/BPE/UTF-8 streaming, GPT-2/ByteLevel JSON, individual-Digits sequence and sparse alphabets; SentencePiece/further pipelines pending | P1 R5 L2 |
| LM-10                         | Causal-LM pretraining: shifted labels, token masks, packed document boundaries, token-normalized loss | CPU/Metal FP32 training, context-preserving packing and finite token-budget batches implemented/qualified; larger workload and precision qualification remain                                                            | P0 R5 L3              |
| LM-11                         | Supervised fine-tuning with token loss masks and selected trainable parameters                        | Implemented original-token loss masks, response-only fixtures/file-backed masks and selected parameters on CPU/Metal; recipes/data remain caller-defined                                                                       | P1 R5 L4              |
| LM-12                         | QLoRA with frozen quantized base and trainable adapters                                               | Planned; quantized backward and precision prerequisites                                                           | P2 R5 L5              |
| LM-13 | Perplexity, token-weighted evaluation, reference-logit checks, LLM benchmarks | Reference-logit checks and controlled CPU/Metal inference baseline implemented through 512-token prompts and 40-token decode; CPU token-weighted perplexity, controlled CPU/Metal fixtures and bounded real-model SmolLM2 LoRA qualification/measurements implemented; larger-corpus/full-parameter training remains | P0 R5 L1/L3 |
| LM-14 | Token-correct gradient accumulation, activation recomputation, training memory policies | Accumulation, optimizer-window resume, FP32 recomputation and opt-in selected-position vocabulary projection implemented/qualified on CPU/Metal; full-context sparse-target and all-supervised controls pass; offloading/advanced memory policies remain | P1 R5 L3/L5 |
| LM-15                         | MoE routing/expert blocks and auxiliary losses                                                        | Planned later expansion; distributed experts require DIST-01                                                      | P2 R5 L6              |
| LM-16                         | Beam search, constrained-decoding hooks, speculative decoding                                         | Planned later expansion; strategy-specific validation required                                                    | P2 R5 L6              |
| LM-17 | Weight-name/layout adapters, aliases, quantized placement and loading policies | Explicit mappings/ties/bounded imports, standard Llama safetensors and Q4_0 GGUF inference implemented; broader formats/families remain | P1 R5 L2 |
| LM-18                         | Preference objectives such as DPO and reference-model handling                                        | Candidate expansion; separate from a full RL platform                                                             | P2 R5 L6              |
| EX-01                         | First-class examples module and shared runner                                                         | Implemented with regression and tiny-transformer examples                                                         | P0 R1                 |
| EX-02 | MLP example | Implemented fluent XOR MLP with definition and weight save/load | P0 R2/R3 |
| EX-03 | Autoencoder example | Implemented bottleneck reconstruction with Trainer, shuffled data, evaluation, and exact resume | P1 R3/R4 |
| EX-04 | CNN example | Implemented two-convolution classifier with held-out evaluation, definition restore and exact training resume | P1 R4 |
| EX-05 / EX-06 / EX-07 | RNN, LSTM, and GRU examples | Implemented delayed-recall classifiers with held-out evaluation, definition restore and exact training resume | P1 R4 |
| EX-08                         | Residual CNN example                                                                                  | Planned follow-on                                                                                                 | P1 after CNN support  |
| EX-09 | Small causal transformer example | Implemented direct and fluent decoder examples with training, restore and cache checks | P0 R5 |
| EX-10                         | Encoder/decoder sequence example                                                                      | Planned later architecture expansion                                                                              | P2 R5 L6              |
| EX-11 | Real pretrained-model inference consumer | SmolLM2 acceptance and isolated six-path CPU/Metal benchmark implemented, with repeated samples, longer references and separate allocation/transfer diagnostics | P0 R5 L2 |
| EX-12 | Small LM pretraining and reproducible resume | Implemented file-backed packed corpus example with held-out perplexity, accumulation and byte-identical resume | P0 R5 L3 |
| EX-13 | Supervised and LoRA fine-tuning examples | Implemented sft/lora runners and isolated real SmolLM2 consumer; frozen-base, byte-identical resume, adapter reload/merge/unmerge, independent reference and eight-case CPU/Metal measurements pass | P1 R5 L4 |
| EX-14 | Sequence batching and data-efficiency consumer | Implemented three equal-corpus small-decoder cohorts, independent full gradients, 24 CPU/Metal policy cases, isolated timing and diagnostics; original pretrained regression retained | P1 R5 L3 |
| EX-15 | Readout attribution and checkpoint IO consumer | Implemented synchronized real-model readout diagnostics and separate paired CPU/Metal persistence-stage measurements; gradients, moments and portable checkpoint bytes checked | P2 R7 |
| EX-16 | Selected-position readout example and matched consumer | Implemented checkpointed LoRA runner, real SmolLM2 dense/selected comparison and fully supervised full-parameter control, with independent references, exact resume and paired CPU/Metal timing | P1 R5 L4 |
| EXEC-01                       | Vectrix CPU migration (`vectrix-core` and `vectrix-ml`)                                               | Implemented on 4.1.0; scalar/SIMD CPU checks pass                                                                 | P0 before R1/GPU      |
| EXEC-02 | GPU adapter, exact mode (vectrix-gpu on the DynamisGPU runtime) | Supplied-weight construction, full FP32 transformer/device-cache inference, SmolLM2 acceptance and checked packed-transformer training verified on Metal; broader training qualification remains | P1 R6 |
| EXEC-04 | GPU adapter, throughput mode (`dynamis-gpu-primitives`) | Bounded/exact-tier selections and full SmolLM2 inference/cache/generation and packed-transformer training verified on Metal; broader training and serving optimizations remain | P1 R6 |
| EXEC-05 | GPU inference path: `PagedKvCache`, GPU `Sampler`, recorded decode steps (`GpuRecording`) | Single-sequence sampling, FP16 paging, recorded decoding and local controlled benchmarks implemented; shared serving orchestration remains | P1 R5/R6 |
| EXEC-03                       | Mixed precision and quantized execution policies                                                      | Q4_0 frozen inference with explicit FP16 activation rounding implemented; broader precision/formats and G-T9 training remain                                | P2 after R6           |
| PERF-01 | Worker scheduling, memory planning, fusion, recomputation | Real-model baselines/recomputation, finite/norm batching, call-scoped throughput GEMM reuse, block archive IO and selected-position readout qualified/measured; base-bound persistence design next; broader submission/allocation work, CPU GQA and broadcasts remain | P2 R7 |
| DIST-01                       | Distributed training/execution                                                                        | Separate future design                                                                                            | P3                    |
| REL-01 | Coordinated candidate distribution and consumer qualification | Local 0.1.0-rc1 bundle qualified with source/Javadocs, local installer, fresh Maven/JPMS consumers and pinned models; final numerical acceptance/publication remain | P0 R7 |

P0 identifies foundations and minimum acceptance tasks for the selected milestone;
it does not make every P0 feature a prerequisite for the first modular release.
P1 completes normal workflows. P2 expands workloads and efficiency. P3 requires a
separately agreed design.

## Adding and prioritizing features

For each new request, record a stable ID, the user task it enables, owning module,
current primitive support, priority, prerequisites, and an observable acceptance
example. Identify upstream numerical requirements separately from NNJava API work.
If an addition changes persistence, ownership, or module dependencies, revisit R0
before assigning it to a phase. Reprioritization should preserve already-delivered
behavior and keep release gates explicit.

## First decisions and next design slice

The module/provider foundation, CPU migration, first NN/LM builders, definition
persistence, CPU cache sessions, supervised Trainer/data APIs, CPU CNN support,
RNN/LSTM/GRU cells/sequences/examples, token generation, and optional byte-level
BPE, neutral GGUF/safetensors readers and explicit pretrained mappings are implemented.
The optional standard Llama adapter and first real checkpoint CPU validation are
also implemented, including supplied-weight Metal model construction/loading and
complete reference-checked FP32 inference in both modes, plus opt-in FP16 paged
attention/recorded decoding in throughput mode. The controlled local inference
baseline is implemented; see [measured results](inference-benchmark-results-2026-11-28.md).
The first quantized placement path is implemented for standard Llama Q4_0 GGUF.
The text workflow, scoped memory contract and controlled floating/Q4_0 benchmarks
are implemented. The longer Q4_0/FP16 gate is closed by tier; next finish bounded
[inference v1](inference-v1.md) release acceptance and packaging.
Shared-cache orchestration, additional formats/families,
branched/residual builders and unbounded token streams
follow independently. Preserve separate correctness and performance milestones
for real-model inference and LM training. Keep nonlinear classifiers
and caller-configured causal models as consumer API tests.

The first CPU [LM pretraining workflow](lm-training.md) is implemented alongside
the open inference precision gate. [FP32 GPU training](gpu-training.md) now has
checked complete Metal steps and [measured scaling evidence](gpu-training-validation-2026-11-28.md).
[FP32 SFT/LoRA](fine-tuning.md) now pass response-mask, frozen-base, factor-gradient,
adapter portability and exact-resume gates on CPU and Metal. Larger training
workloads, mixed precision, offloading and QLoRA retain separate acceptance tasks.
[FP32 activation checkpointing](activation-checkpointing.md) now supports configurable
segments, dropout/LoRA and exact resume on CPU and both Metal modes.
The [bounded real-model LoRA batch](pretrained-fine-tuning-validation-2026-11-28.md)
now completes qualification, independent reference, persistence and controlled
timing/memory comparisons. [Batched finite checks/norm readbacks](gradient-readback-batching-validation-2026-11-28.md)
now pass all eight provider/policy gates and matched measurements.
[Call-scoped throughput GEMM reuse](matrix-scratch-reuse-validation-2026-11-28.md)
also passes unchanged checkpoints, ownership/completion and memory checks.
[Finite sequence batching](data-efficiency-validation-2026-11-28.md) now preserves
canonical contexts while supporting dynamic padding, length buckets and token
budgets, with objective/gradient, stochastic resume and separate CPU/Metal
measurements. [Readout/IO profiling and byte-compatible block archives](readout-and-checkpoint-costs-2026-11-28.md)
are now qualified. [Selected-position readout](selected-readout-validation-2026-11-28.md)
now adds opt-in supervised-position projection with full context, independent
references and matched sparse/all-supervised measurements. The next bounded
step is the [base-bound persistence design](training-optimization-next.md);
broader PERF-01 work remains open.
