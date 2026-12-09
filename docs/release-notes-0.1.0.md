# NNJava 0.1.0 release notes

Released 2026-12-09 as the GitHub Maven bundle `nnjava-0.1.0-maven.zip` (release `v0.1.0`). Every required
acceptance gate in the [release manifest](../release/manifest.json) is closed.

**Install:**
1. Install the Vectrix 5.0.0, DynamisGPU 2.0.0 and DynamisMLKernels 0.1.0 bundles.
2. Check `nnjava-0.1.0-maven.zip` against its published SHA-256, extract it, and run `python3 install.py`.

The [release guide](release-guide.md) describes how the bundle is built and verified.

## Included capabilities

Java 25 modular NN/LLM construction, first-order autograd, fluent definitions,
CPU supervised training/resume, CNN and RNN/LSTM/GRU examples, standard Llama
loading, optional ByteLevel tokenization, token/text generation, scoped storage
budgets, and optional Metal exact/throughput inference. Q4_0 weights remain packed
and use the published FP16-input/FP32-output projection contract.

Use `nnjava-bom` for capability modules, `nnjava` for the CPU convenience starter,
or `neuralnetworks` for the compatibility starter. The optional `nnjava-inference`
workflow does not pull concrete backends, training or data into applications.
The examples artifact is included. Benchmark/integration-test artifacts are not
part of the public distribution or BOM.

## Migration and operational boundaries

- Public packages are `org.dynamisengine.nn.*`; JPMS names are checked against the
  [release manifest](../release/manifest.json). Follow [module migration](module-migration.md)
  for split artifacts and the GPU runtime's qualified resource opens.
- Add the desired numerical provider explicitly. CPU consumers need Vectrix;
  GPU consumers add the optional backend and installed native runtime. Numerical
  dependencies are Vectrix 5.0.0, DynamisGPU 2.0.0 and DynamisMLKernels 0.1.0.
- Select host or provider sampling explicitly. Exact GPU mode supports greedy
  provider selection; stochastic device sampling uses throughput mode.
- Memory policies cover declared payloads and individual tensor allocations;
  they are not a total heap/VRAM cap. Models, sessions and contexts retain their
  documented ownership and close order.
- Safetensors floating inputs expand to FP32. Frozen Q4_0 models reject training
  and complete state-dict capture; reload their original GGUF for inference.
- Existing version-1 weight/checkpoint compatibility remains tested. Automatic
  architecture-definition schema migration is not supplied.

## Accepted numerical scope

The longer Q4_0/FP16 paging/recording gate (`Q4-FP16-LONG`) is closed by tier. The
throughput tier keeps production selection and is accepted against the FP32-attention
oracle within a documented maximum absolute error of 0.050. The exact tier
(`-Ddynamisgpu.reproducible=true`, FP32 attention probabilities) passes the strict
gate against a declared precision-matched reference. See the
[tier decision and results](q4-fp16-long-tiers-2026-12-08.md) and the earlier
[precision investigation](quantized-precision-investigation-2026-11-28.md).

Q4_0 with fixed FP32 KV on the 512+40-token workload is accepted within a documented
maximum absolute error of 0.048 of the same oracle. The 2026-11-28 result was 0.0335
under the strict gate. Since DynamisGPU 1.15.0 its decode value product runs the
SKINNY GEMM, about 3.6 times more accurate per operation; see
[Q4_0 with fixed FP32 KV](q4-fixed-fp32-kv-2026-12-09.md).

Both bounds are derived from the spread across summation orders: the worst of seven valid FP32 orders on an
independent CPU model, plus 10%. They are not single observed maxima. A new kernel order is admitted first by
its error per operation against FP64.

SentencePiece, additional quantized formats/model families, corpus LM pretraining,
SFT/LoRA/QLoRA, continuous batching/shared prefixes, general mixed-precision
training, native Vulkan acceptance and distributed execution remain future work.
See the [release guide](release-guide.md) for artifact verification and the
[master roadmap](roadmap.md) for the full backlog.
