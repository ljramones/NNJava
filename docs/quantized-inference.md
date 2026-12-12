# Quantized GGUF inference

`nnjava-pretrained` supplies `GgufLlamaCheckpoint`, an explicit local Llama-family
adapter. Quantized math uses DynamisGPU **1.14.1**; Vectrix stays **4.1.0**. The
optional GPU backend has no production dependency on pretrained, NN, transformer,
generation, tokenizer, training or data modules.

## Supported files and execution

- Little-endian GGUF v3, `general.architecture=llama`, standard bias-free
  RMSNorm/SwiGLU decoder, full unscaled RoPE and causal MHA/GQA/MQA.
- Q4_0 matrices; mixed F32/F16 matrices and F32/F16 normalization weights are
  supported. Missing `output.weight` means a readout tied to `token_embd.weight`.
- Explicitly selected `dynamis-gpu-throughput` provider on FP16-capable hardware.
  Q4_0 has no CPU or exact-mode fallback. Floating-only files can also load on CPU.
- Fixed FP32 KV, FP16 paged KV and recorded FP16 decode use the existing inference
  sessions and generation adapters. Paging/replay remain batch-one causal policies.

The loader validates names, shapes, types, configuration, context capacity and
provider support before allocating weights. It reverses GGUF's interleaved Q/K
row order into NNJava's split-half order by copying complete encoded rows.
`GgufBlocks.fromGgml` losslessly repacks codes/scales; no weight requantization or
full FP32 copy occurs. F32/F16 imports stage one tensor at a time. The default per-tensor import-payload limit is 256 MiB; `WeightLoadLimits`
can change it explicitly. Packed provider bytes and expanded floating bytes are
checked before loading. See the [memory contract](inference-memory.md).

Q4_K/Q5_K/Q6_K, rotary scaling, partial RoPE, sliding-window attention, biases,
extra tensors and unsupported architectures fail explicitly. This profile does
not imply compatibility with every file labelled “Q4” or “Llama”. The separate
ExpressoInference engine (formerly `nnjava-gguf-metal`) keeps its own dependency
and support boundary.

## Application use

Select a device using the existing provider discovery API; `deviceId` below is
that selected device's ID. The application supplies a compatible tokenizer and
prompt IDs, special tokens and chat formatting.

```java
var checkpoint = GgufLlamaCheckpoint.open(Path.of("model.gguf"));
try (var context = ExecutionContext.open("dynamis-gpu-throughput", deviceId);
     var model = checkpoint.load(context, 1024);
     var generation = DeviceGenerationSession.builder()
         .model(model, InferenceOptions.pagedFp16())
         .sampling(s -> s.temperature(0))
         .maxNewTokens(64)
         .stopTokenIds(eosTokenId)
         .build()) {
    var result = generation.generate(promptIds, token -> {
        consumeToken(token.tokenId());
        return GenerationSession.Decision.CONTINUE;
    });
}
```

Prompt plus generation budget must fit the selected capacity. Returned models
start in evaluation mode and reject training/tapes. Normalization and any floating
matrices remain mutable FP32 parameters; changing them invalidates existing
session state. Models retain frozen storage, including shared embedding/readout;
sessions borrow the model. Close sessions/generation before the model and context.
The mapped file closes before `load` returns. Context closure also releases
forgotten quantized resources after accepted work finishes.

For custom compositions, `ExecutionContext.quantizedWeights(spec, bytes)` returns
an owned `QuantizedWeights` handle, with `retain`, `project` and `gather`.
`Linear`/`Embedding` can retain it, and a causal definition's
`buildInference(context, canonicalBindings)` accepts checked matrix paths from
`matrixShapes()`. Frozen matrices do not appear in `namedParameters`.
`Module.hasFrozenWeights()` exposes this distinction. `StateDict` rejects capture
and restore for these models; reload their original GGUF instead of writing an
incomplete floating checkpoint.

## Numerical contract and verification

Projection casts FP32 activations to FP16, then calls upstream `QuantizedGemm`
with FP32 output. Its fixed block accumulation differs from ordinary FP32 GEMM;
compare against that contract, and assess quantization quality separately from
runtime correctness. Embedding returns exactly `QuantizedMatrix.value`.
`GpuBackend.quantizedAccuracyContracts()` exposes the selected contracts.
In 1.14.1, `Embedding.contract(FP32)` throws because its EXACT reference name is
empty; the adapter supplies the same documented contract with the reference named.
The kernel is unchanged.

Portable tests cover floating GGUF row conversion, malformed/unsupported files,
capability preflight, reference-counted ownership, draining and forgotten handles.
Metal tests compare skinny/tiled projections bit for bit with upstream references,
and three original tiny Torch fixtures cover Q4_0/tied, mixed/untied and floating
models across full, cached, paged, recorded and generation paths. Floating-model gates remain `0.003 + 0.0003*abs(reference)` for FP32 execution
and `0.03 + 0.003*abs(reference)` for FP16 paging. Quantized models also use the
existing FP16 gate, **including with FP32 KV**, because every quantized projection
rounds activations to half. The consumer separately records stricter FP32-gate
violations, and requires exact greedy token agreement. These gates assess runtime
agreement with the quantized reference, not quality against original weights.

```sh
mvn -Psimd,gpu,metal,benchmarks install
mvn -f examples/pom.xml -Pgpu verify
python3 tools/verify_module_consumers.py --gpu-metal
```

The packaged `example.GgufConsumer` runs without a CPU provider or training/data
modules. To export the pinned local SmolLM2 checkpoint for independent verification,
use the pinned Python reference environment from [model validation](pretrained-model-validation.md):

```sh
R=${NNJAVA_REFERENCE_HOME:-$HOME/.cache/expresso-bench/nnjava-reference}   # tools/pretrained/setup_reference_environment.sh
"$R/venv/bin/python" tools/pretrained/generate_gguf_fixture.py \
  --model "$R/smollm2-135m" --output /tmp/smollm2-q4
python3 tools/verify_module_consumers.py --gpu-metal \
  --gguf-dir /tmp/smollm2-q4 --gguf-report /tmp/gguf-verification.json
```

The exporter is development verification tooling, not an operational dependency
or a production quantizer. Large assets stay outside Git. It records the GGUF
hash and independent Torch logits using fixed quantized block sums, DynamisMLKernels'
contract v2 C2.1 order (16 accumulators combined at strides 8, 4, 2, 1 for passes of
at most 16 rows; blocks in order above), and the same FP16 input boundary. The
reference records the contract id `q4_0-fp16-input-fixed-block-sums-v2`; references
written for v1 (0.1.x's 32 lanes) are refused. Embedding
values are decoded independently; norms and attention use Torch FP32. Correctness results are separate from throughput benchmarks and model
quality evaluations.

[Real SmolLM2 verification](gguf-validation-2026-11-28.md) records the accepted
model-level results, precision diagnosis and artifact hashes.
[Controlled measurements](quantized-benchmark-results-2026-11-28.md) compare
Q4_0 with the floating throughput paths under matching prompt and token budgets.
The short comparison and longer fixed-FP32-cache case passed on 2026-11-28. Since
DynamisGPU 1.15.0, the longer fixed-FP32-cache case is accepted within a documented
0.048 bound of the FP32-attention oracle. Its decode value product now uses the
SKINNY order, which is more accurate per operation; see
[Q4_0 with fixed FP32 KV](q4-fixed-fp32-kv-2026-12-09.md).
Longer Q4_0 with paged/recorded FP16 is accepted per tier: the default throughput
tier within a documented 0.050 bound of the FP32-attention oracle (both bounds are derived from the spread across
summation orders), and the exact
tier (`-Ddynamisgpu.reproducible=true`) under the strict gate against a declared
precision-matched reference. See [Q4-FP16-LONG by tier](q4-fp16-long-tiers-2026-12-08.md).
