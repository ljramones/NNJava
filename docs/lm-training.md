# CPU language-model pretraining

`nnjava-data` supplies immutable token corpora and document-aware packing.
`nnjava-training` supplies batch input bindings, token-weighted accumulation,
perplexity and corpus-checked resume. This guide demonstrates FP32 CPU through
Vectrix 4.1.0. The same workflow now supports [FP32 GPU training](gpu-training.md)
on Metal in both modes with explicit supplied weights. [Activation checkpointing](activation-checkpointing.md)
now recomputes configurable decoder segments on CPU/Metal; mixed precision remains
separate work. [SFT and LoRA](fine-tuning.md) reuse this
workflow with response masks and explicit parameter selection.

## Token corpora and packing

Tokenization, train/validation splits and BOS/EOS insertion belong to applications.
Supply nonnegative INT32 token documents with `TokenCorpus.of(List<int[]>)` for a
defensively copied fixture, or write a disk corpus from an `Iterable<int[]>`:

```java
TokenCorpus.write(Path.of("training.nnjt"), tokenizedDocuments);
try (var corpus = TokenCorpus.open(Path.of("training.nnjt"));
     var data = PackedTokenDataset.builder(corpus)
             .vocabularySize(32_000).sequenceLength(256)
             .paddingToken(0).ignoreIndex(-100).packDocuments(true).build();
     var loader = DataLoader.builder(context, data)
             .batchSize(4).shuffle(true).seed(42).build()) {
    // Train with the explicit batch binding below.
}
```

The writer atomically replaces the destination after successful validation/write.
Version-1 `.nnjt` files store a big-endian `NNJTOK01` header, document count and
length-prefixed INT32 documents. Opening scans/validates the file and fingerprints
its bytes with SHA-256. Reads materialize only requested token slices. Keep open
files immutable. The corpus owns its channel, the dataset borrows the corpus, and
the loader borrows the dataset; close resources in reverse construction order.
Memory holds one offset/length per document and descriptors per fragment/row.
This is a finite indexed corpus, not an unbounded streaming loader.

Each length-`N` document contributes exactly `N-1` next-token prediction pairs.
Targets never cross documents. Empty/single-token documents contribute none;
include EOS explicitly to teach termination. Long documents split into independent
context fragments: the preceding fragment's final target becomes the next
fragment's first input, with earlier context truncated. Positions reset per
fragment. `packDocuments(false)` pads each document's final fragment instead of
filling the same row with another document.

For packing without additional context fragmentation, choose
`.packing(TokenPacking.PRESERVE_CONTEXT)`. [Sequence batching](sequence-batching.md)
also documents dynamic padding, stable length buckets and padded token budgets.
These options apply to finite indexed corpora and preserve response loss masks.

Both token-dataset builders also accept `.selectedTargets(true)` to add compact
`selected_indices`/`selected_labels`. The [selected-position guide](selected-position-readout.md)
binds them to FP32 vocabulary projection with full decoder context. Input budgets
still count padded inputs; fully supervised batches may pay gather overhead
without reducing projected work.

| Batch field | Type/shape | Meaning |
| --- | --- | --- |
| `tokens` | INT32 `[B,T]` | Inputs; padding is a valid vocabulary ID |
| `labels` | INT32 `[B,T]` | Shifted targets; padding uses `ignoreIndex` |
| `positions` | INT32 `[B,1,T]` | Fragment-local RoPE positions |
| `allowed` | BOOL `[B,1,T,T]` | Causal attention within the same fragment |

Padding queries attend only to themselves and have ignored labels, avoiding fully
masked softmax rows. Real tokens cannot attend to padding or another document.
The explicit CPU mask costs `O(B*T*T)` storage; choose lengths/batch sizes
accordingly. This path does not claim fused packed attention or GPU efficiency.

## Fluent training and evaluation

Build a matching `CausalLanguageModel` and bind all inputs explicitly:

```java
try (var trainer = Trainer.builder().model(model).fields("tokens", "labels")
        .forward("packed-causal:v1", batch -> {
            try (var tokens = batch.get("tokens"); var mask = batch.get("allowed");
                 var positions = batch.get("positions")) {
                return model.forward(tokens, mask, positions);
            }
        })
        .objective(Objectives.crossEntropy(-100)).accumulationSteps(4)
        .optimizer(Optimizers.adamW().learningRate(.001f).define())
        .clipGlobalNorm(1).build()) {
    trainer.fit(training, validation, 10);
    System.out.println(trainer.evaluate(validation).perplexity());
    trainer.save(Path.of("training.nnj"), training);
}
```

`BatchForward` borrows its batch/model and returns owned predictions. Its stable
identity covers input-binding semantics and is checked on resume. Training keeps
its existing module boundaries; it has no transformer/tokenizer dependency.
Ordinary single-input models need no custom forward binding. Explicit model
positions must be INT32 `[B,1,T]` within context length. Existing ordinary forward
and cached inference retain their position behavior.

Accumulation defaults to one microbatch. Larger windows accumulate each batch's
valid-token gradient sum and divide once by the window's total valid targets,
then clip and update. Tapes/batches are released between microbatches. Zero-token
batches count toward window size; all-zero windows skip optimizer/schedule
updates. Short final epoch windows normalize by their actual token counts.
Evaluation aggregates by valid tokens, reports `exp(loss)` perplexity, and
preserves loader position/module modes. Empty evaluation has NaN perplexity;
very large losses can overflow perplexity to infinity.

## Checkpoint and interruption contract

Optimizer windows are atomic. Stops, STEP callbacks and periodic saves occur
between windows. `maximumBatches` never splits one: it returns `BATCH_LIMIT` if the
next complete window will not fit, possibly doing no work for a small limit.
Periodic intervals crossed during a window trigger a save at its end. Progress
counts microbatches separately from optimizer steps. No pending gradients need
checkpoint storage, and interruption preserves the uninterrupted update schedule.

Reopen the corpus, rebuild the same configuration, then call
`trainer.restore(path, training)`. Checkpoints include content/layout identity,
loader cursor/order, forward/accumulation settings, weights/dropout state,
optimizer/schedule state, partial metrics and stopping state. Content, boundaries
and packing mismatches fail before live restore mutation. Generic datasets can
override `Dataset.checkpointIdentity()`; its empty default is application-managed.
Version-1 unary Trainer checkpoints remain readable with default accumulation
and application-managed identity. Validation corpus selection remains external.

A pre-update failure rolls back the whole window's loader/dropout state and
clears gradients; an optimizer/post-update failure requires a checkpoint restore.
Exact resume assumes matching data, configuration and numerical backend.

## Runnable acceptance example

```sh
mvn install
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=lm-pretraining
```

This offline fixture writes/reopens a corpus, defines a tied GQA/RoPE decoder,
packs documents, accumulates gradients, measures held-out perplexity and verifies
byte-identical resumed/uninterrupted final checkpoints. It demonstrates workflow
correctness, not real-model training performance. Inference release gates remain
unchanged.

The [validation record](evidence/lm-training-2026-11-28.json) records 387 passing
CPU/Metal/benchmark regression tests, 302 passing SIMD CPU tests, independent
Maven/JPMS consumers and the new corpus pretraining acceptance checks.
