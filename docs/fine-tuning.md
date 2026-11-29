# Supervised fine-tuning and LoRA

NNJava provides response loss masks, explicit trainable-parameter selection and
FP32 LoRA on existing `Linear` modules. The same Trainer workflow runs on scalar
or SIMD Vectrix CPU and native Metal in exact and throughput modes. Applications
own tokenization, BOS/EOS, chat formats, data splits and training recipes.

## Response-only data

```java
try (var data = SupervisedTokenDataset.builder()
        .vocabularySize(32_000).sequenceLength(256)
        .example(promptIds, responseIds) // Include desired BOS/EOS explicitly.
        .build();
     var training = DataLoader.builder(context, data)
        .batchSize(4).shuffle(true).seed(42).build()) {
    // Bind tokens, allowed and positions using the Trainer below.
}
```

The convenience builder defensively copies examples. For arbitrary supervised
positions, use `.example(tokenIds, booleanLossMask)`. Flags align with **original
token positions**, before next-token shifting: `[BOS, prompt, answer, EOS]` and
`[false, false, true, true]` produce labels `[-100, answer, EOS]` for the first
three inputs. The first original token has no predecessor and contributes no
target. This is a binary loss mask, not fractional per-token weighting.

Prompt tokens remain visible as context; their representations can still receive
gradients from supervised responses. Attention stays document-local and causal.
Packing, fragment lookahead and positions follow [LM pretraining](lm-training.md).
An all-masked window advances the loader without updating weights or schedules.

For larger, finite file-backed datasets, write two `TokenCorpus` files with equal
document counts/lengths: token IDs and 0/1 flags. Pass the second open corpus to
`PackedTokenDataset.builder(tokens).lossMask(flags)`. The dataset borrows both
corpora; keep them immutable and close them after the dataset. Resume identities
include mask content as well as tokens and packing configuration. This indexed
path supports [length buckets and token-budget batching](sequence-batching.md).
Use `.packing(TokenPacking.PRESERVE_CONTEXT)` when comparing packed/unpacked
objectives without additional fragment splits. Unbounded streams remain separate work.

For sparse response masks, opt into `.selectedTargets(true)` and
`CausalLanguageModel.forwardSelected(...)` as shown in the
[selected-position guide](selected-position-readout.md). Bind `selected_labels`
and a distinct stable Trainer forward ID. This retains every decoder input but
projects only supervised rows across the vocabulary. The dense path remains the
default; compare whole-update cost for your workload.

## Choose trainable parameters before building a Trainer

```java
Parameters.trainOnly(model, "output.weight");
// Or select names with a predicate, freeze/unfreeze the whole model,
// or call parameter.trainable(false) on individual FP32 leaf parameters.
System.out.println(model.trainableParameters().keySet());
```

Exact names reject unknown names. Predicate selections must match a parameter.
Selecting any alias selects its shared leaf; tied embedding/readout weights
cannot be frozen independently. Freezing clears existing gradients. Frozen
leaves still participate in forward and input-gradient calculations, but receive
no leaf gradient or optimizer slots, decay or updates. Configure outside a tape
with no outstanding saved values. Rebuild the optimizer/Trainer after changing
trainability or attaching adapters. Trainers reject changed selections; optimizers
reject changed trainability among their bound parameters.

```java
try (var trainer = Trainer.builder().model(model).fields("tokens", "labels")
        .forward("sft-packed:v1", batch -> {
            try (var tokens = batch.get("tokens"); var mask = batch.get("allowed");
                 var positions = batch.get("positions")) {
                return model.forward(tokens, mask, positions);
            }
        })
        .objective(Objectives.crossEntropy(-100)).accumulationSteps(4)
        .optimizer(Optimizers.adamW().learningRate(.001f).define())
        .clipGlobalNorm(1).build()) {
    trainer.fit(training, validation, 10);
    trainer.save(Path.of("sft-training.nnj"), training);
}
```

Loss, accuracy and perplexity count only supervised targets. Ordinary full-model
fine-tuning uses the same masked data without freezing parameters.

## Attach low-rank adapters

```java
var adaptation = Lora.builder(model)
        .targetSuffixes("attention.query", "attention.value")
        .rank(8).alpha(16).dropout(.05f).seed(42)
        .apply();
// Build the Trainer after applying the adaptation.
```

Each selected projection computes `x Wᵀ + (alpha/rank) dropout(x) Aᵀ Bᵀ`,
with `A[rank,input]` and `B[output,rank]`, named `path.lora.down/up`.
CPU initialization uses Vectrix normal values for A and zeros for B, preserving
initial logits. Base parameters freeze by default; `.freezeBase(false)` leaves
their existing flags intact. Explicit `.targets("output")`, suffixes or
`.matching(path -> ...)` select Linear paths. `"$"` selects a root Linear.
Misspelled targets fail before allocation. A model can have one attached LoRA
definition; shared parameter leaves are supported, reused module instances are
rejected. Definitions round-trip through `metadata()`/`fromMetadata()`.

GPU random initialization is deliberately unsupported. Apply with
`.initialization(ParameterInitialization.ZEROS)` and supply nonzero A (with zero B)
from application weights or a CPU-initialized state before training. A=B=0 yields
zero factor gradients. Loading an adapter file constructs zero storage and fills
both factors without invoking a random initializer or CPU numerical fallback.

LoRA currently requires FP32 base parameters. Quantized frozen inference weights
cannot be adapted: QLoRA needs separately verified quantized input gradients and
precision policies. [FP32 activation checkpointing](activation-checkpointing.md)
can already reduce LoRA training activations, including when the frozen embedding
output does not require gradients.

## Adapter portability and full training resume

```java
LoraAdapters.save(Path.of("adapter.nnj"), adaptation);
// Build/load the identical FP32 base model first:
var restored = LoraAdapters.read(Path.of("adapter.nnj")).attachTo(baseModel);
```

The CRC-checked adapter archive stores A/B tensors and the resolved definition,
plus a SHA-256 identity of base configuration, names, shapes, aliases and FP32
bits. It omits base tensors, optimizer state and dropout counters. Loading checks
base identity and all tensor names/shapes before normal graph mutation. Fingerprinting
reads one base parameter to host memory at a time, including on GPU; this is
intentional persistence work. `.restore(existingAdaptation)` loads into an
already matching unmerged definition.

Use **Trainer checkpoints** for exact training resume. Rebuild the base model,
apply the same LoRA definition or freezing selection, then construct the Trainer
and restore. Checkpoints validate the trainable names/shapes/alias selection and
restore weights, optimizer slots, dropout counters, loader state and metrics.
Model-only state does not set trainability flags. Trainer metadata version 4
records the selection and training execution configuration. Legacy v1/v2 metadata
migrates only for an all-trainable model; v1/v2/v3 requires default execution settings. A base architecture definition file does not implicitly
recreate attached adapters; retain `Lora.Definition` separately.

## Merge and inference sessions

Set the whole model to evaluation mode, then call `adaptation.merge()` to fold
`(alpha/rank) BA` into selected **frozen, untied** base weights. Unmerged inference
supports tied weights; merging a shared leaf is rejected because it would also
change another projection. `unmerge()` restores a device backup of the original
base bits. Backups cost one base matrix per merged target. Merged logits use a
different floating-point operation order; check a suitable numerical tolerance.

Merged training, active-tape execution and archive save/load are rejected. Changes
to A/B invalidate merged forward execution; external changes to merged base
weights also block unmerge to avoid overwriting them. Unmerge before saving an
adapter or checkpoint. Backend execution failures can leave partial changes;
discard a failed context and restore a known checkpoint.

Attach adapters **before** creating an inference session. Structural attachment
invalidates old sessions permanently. Weight updates and merge/unmerge invalidate
cached keys/values through the normal parameter-version guard; reset the session
before reuse after a weight change.

## Runnable checks

```sh
mvn install
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=sft
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=lora
python3 tools/verify_module_consumers.py --gpu-metal
```

The small CPU examples verify response-only learning, unchanged frozen weights,
byte-identical resume and adapter reload/merge/unmerge. The external GPU-only
JPMS consumer checks both Metal modes with the CPU numerical backend absent.
These are deterministic API/correctness fixtures. The separate
[pretrained-model workflow](pretrained-fine-tuning.md) exercises actual SmolLM2
weights, its full vocabulary and tokenizer, and adds independent gradient checks
and isolated measurements on a declared small text fixture.

Recorded [2026-11-28 validation](evidence/fine-tuning-2026-11-28.json) contains
420 passing Java tests in each scalar/Metal and SIMD/Metal suite, 19 portable
Python checks, the external consumer results and artifact hashes. Legacy v1/v2
Trainer migration also passes with the new selection metadata removed. The
existing unpublished RC1 ZIP remains byte-identical; these changes do not replace
its qualified payload or close the separate longer Q4_0/FP16 inference gate.
