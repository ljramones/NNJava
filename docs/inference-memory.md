# Inference context and storage limits

NNJava exposes checked payload plans and independent limits for loading and
batch-one causal generation. Defaults retain unlimited weight/cache/logit budgets
and the existing 256 MiB import-payload limit. The supported stack remains Java
25, Vectrix 4.1.0 and DynamisGPU 1.14.1.

## What each limit means

| Limit | Enforcement and scope |
| --- | --- |
| `TensorAllocationLimit.maxBytes` | One NNJava tensor buffer's requested payload, including GPU adapter packing buffers. Checked by the CPU/GPU backend before allocation. Excludes provider workspace, native quantized storage and native paged pools. |
| `InferenceLimits.maxWeightBytes` | Unique persistent FP32/packed weight payload. Checked before loading; tied embeddings/readout count once. A borrowed model is checked before binding, after its caller has allocated it. |
| `maxImportTensorBytes` | Maximum of a source tensor's bytes and its expanded FP32/provider-packed payload. Defaults to 256 MiB; configurable up to `Integer.MAX_VALUE`. This is not the sum of transient loading copies. |
| `maxKvCacheBytes` | Total K/V payload of one request's full configured cache, including page rounding. Checked before opening its cursor. |
| `maxLogitsBytes` | Maximum individual FP32 prefill/decode output payload, checked before the request. Prefill currently materializes `[1,prompt,vocabulary]`. |
| `maxContextTokens` | Maximum selected model capacity. Set `contextLength` accordingly; requested capacity is not silently reduced. |
| `maxPromptTokens`, `maxNewTokens` | Encoded prompt and configured generation budgets. Checked before opening a cursor; prompt plus the full generation budget must fit capacity. |

Model policies are inherited by text sessions. `.generation().limits(...)` can
tighten them; intersecting policies prevents a session from weakening its owner.
Import limits apply at loading, not retrospectively to an existing model.

## Configure and inspect

```java
long mib = 1024L * 1024;
var limits = InferenceLimits.builder()
    .maxWeightBytes(768 * mib).maxImportTensorBytes(128 * mib)
    .maxKvCacheBytes(128 * mib).maxLogitsBytes(64 * mib)
    .maxContextTokens(1024).maxPromptTokens(256).maxNewTokens(64)
    .build();

try (var context = ExecutionContext.cpu(new TensorAllocationLimit(128 * mib));
     var text = TextModel.builder().safetensors(modelDirectory)
         .tokenizer(tokenizerPath, TokenizerAssets.Options.gpt2())
         .contextLength(1024).limits(limits).build(context);
     var session = text.generation().hostSampling()
         .sampling(s -> s.temperature(0)).maxNewTokens(64).build()) {
    var plan = session.memoryPlan(prompt); // no tensor/cache allocations
    System.out.println(plan.weightBytes());
    System.out.println(plan.kvCacheBytes());
    var result = session.generate(prompt);
}
```

Use `ExecutionContext.open(providerId, deviceId, tensorLimit)` for another provider,
and explicitly select provider sampling/FP16 paging as in the
[text workflow](text-inference.md). A finite tensor policy is rejected for
providers that cannot enforce it; it is never silently ignored.

Before constructing a model, obtain `LlamaCheckpoint.storagePlan()` or
`GgufLlamaCheckpoint.storagePlan()`. `plan.summarize(context)` reports source
bytes, unique resident weight bytes and largest source/import payloads. The
mapping closes before return. Tied duplicate HF readouts may require comparing
mapped source bytes; planning creates no numerical buffers or FP32 copies.

Combine the summary with `InferenceMemoryPlan.forDefinition(definition,
summary.weightBytes(), context, options, promptTokens, maxNewTokens)` to plan
cache/logit payloads before loading. Quantized plans require a provider that
reports its packed size; no CPU dequantization or guessed FP32 expansion is used.

Direct loaders accept `WeightLoadLimits`. Preflight checks names, coverage,
shape, type and import budgets before allocating weights.
`definition.parameterShapes()` exposes canonical geometry;
`model.weightStorageBytes()` reports actual unique weight payload, including
shared frozen matrices.

## Interpreting the numbers

For layers `L`, KV heads `H`, head width `D` and capacity `C`, fixed FP32 K/V
payload is `2 * L * H * D * C * 4`. Paged FP16 uses
`2 * L * H * D * roundUp(C,pageSize) * 2`. Arithmetic is checked. Page rounding
can make a small FP16 pool larger than a fixed FP32 cache. GPU BOOL uses 32-bit
words; FP16/BF16 buffers are padded to whole words. The provider's
`tensorAllocationBytes` query includes this padding.

`knownPayloadBytes()` adds weights, K/V and one largest output. It is a known
payload subtotal, **not a peak-memory estimate**. It excludes activations,
provider workspace, recording resources, page/status tables, loading copies,
Java object/array headers, gradients and unrelated allocations. Token budgets
are checked after tokenization; input/output strings and tokenizer heap
allocations are outside these payload limits.

Policies do not reserve memory or cap aggregate heap, process usage, driver pools
or device working set. Separate requests/models have separate admission budgets.
Use profiling/provider statistics to size workspace headroom; existing diagnostics
distinguish requested payload from pool-used, pool-reserved and device-budget
figures.

## Failure and cleanup

`MemoryLimitException` exposes the resource, required bytes and limit. Token and
capacity violations use `IllegalArgumentException`; unsupported policies use
`UnsupportedOperationException`. Preflight rejection leaves the context healthy
and allocates no model/cache/output buffers. Zero-generation requests need no
cache or logits.

The tensor policy also guards intermediate buffers outside the subtotal. When
such an allocation is refused, the request's cursor and temporaries close. A
healthy context can run a smaller request; CPU and Metal tests cover this. A
provider-submission failure may invalidate the context under the normal runtime
contract; close that context.

Generic host/tensor adapters expose only token metadata. They support token
limits, but finite storage budgets/reports require a `CausalLanguageModel`.
NNJava refuses to invent allocation geometry for an unknown implementation.

Provider authors implement `tensorAllocationBytes`, `configureTensorAllocationLimit`
and `maxTensorAllocationBytes` to honor the buffer contract. Quantized importers
also implement `quantizedWeightBytes`. Numerical kernels and accuracy contracts
are unchanged.

[Verification results](inference-memory-validation-2026-11-28.md) include exact
boundary, cleanup and real-model CPU/Metal evidence.
