# Selected-position vocabulary readout

`CausalLanguageModel.forwardSelected` projects only requested token rows across
the vocabulary. Both token-dataset builders offer `.selectedTargets(true)` to
prepare matching compact labels and indexes. Full decoder context, attention,
positions and ordinary Trainer objectives remain available.

## Fluent training binding

```java
try (var data = SupervisedTokenDataset.builder()
        .vocabularySize(vocabularySize).sequenceLength(contextLength)
        .packing(TokenPacking.PRESERVE_CONTEXT).selectedTargets(true)
        .example(promptIds, responseIds).build();
     var loader = DataLoader.builder(context, data)
        .batchSize(4).tokenBudget(512).shuffle(true).seed(42).build();
     var trainer = Trainer.builder().model(model)
        .fields("tokens", "selected_labels").accumulationSteps(4)
        .forward("causal-selected:v1", batch -> {
            try (var tokens = batch.get("tokens"); var allowed = batch.get("allowed");
                 var positions = batch.get("positions"); var rows = batch.get("selected_indices")) {
                return model.forwardSelected(tokens, allowed, positions, rows);
            }
        })
        .optimizer(Optimizers.adamW().learningRate(.001f).define())
        .clipGlobalNorm(1).build()) {
    trainer.fit(loader, 10);
    trainer.save(Path.of("selected-training.nnj"), loader);
}
```

Applications supply a matching FP32 model/context, vocabulary, tokenization and
BOS/EOS policy. Enable the same dataset fields for validation. Ordinary cross
entropy, accuracy, valid-token weighting and perplexity operate on compact labels
without changing the generic Trainer or adding transformer dependencies to it.

## Dataset fields and ownership

The option is supported by `PackedTokenDataset` and `SupervisedTokenDataset`.
Existing fields remain unchanged:

| Field | Shape/type | Meaning |
| --- | --- | --- |
| `tokens`, `labels` | INT32 `[B,T]` | Original inputs and shifted dense targets |
| `positions` | INT32 `[B,1,T]` | Original fragment-local positions |
| `allowed` | BOOL `[B,1,T,T]` | Causal document-local attention |
| `selected_indices` | INT32 `[N]` | Flattened input-grid rows in increasing order |
| `selected_labels` | INT32 `[N]` | Corresponding labels unequal to the ignore index |

Indexes use the **actual padded batch width**, including with dynamic padding,
length buckets and token budgets. They are constructed from existing host integer
arrays before upload. Selection does not change packing, split contexts, remove
prompt inputs or alter response-mask alignment. Budget still counts input slots,
including unsupervised context; it does not count only selected targets.

`Batch` owns all fields; `get()` returns a retained handle to close. All-ignored
batches contain empty compact fields. Trainer skips their forward/optimizer work
and does not advance model random streams; empty selections need not be passed
to the model directly. Defaults retain the original four fields and identities.

## Direct model contract

`forwardSelected(tokens, allowed, positions, selectedRows)` returns an owned FP32
`[N,vocabulary]` tensor. `selectedRows` must be INT32 `[N]`, nonempty, strictly
increasing, unique and within flattened `[batch,time]`. All inputs belong to the
model context. Invalid selection metadata is rejected before stochastic forward
work or model mutation. INT32 metadata validation may read indexes to the host;
it does not invoke a CPU numerical backend.

The full decoder and final normalization run first; rows are gathered immediately
before projection. Prompt representations can still receive gradients through
attention. Gather backward uses existing deterministic scatter-add operations.
Tied/untied output weights and unmerged FP32 LoRA remain supported. Selecting
rows does not make quantized inference weights trainable; frozen inference models
reject this entry point. Required gather/backward capability fails explicitly.

Ordinary dense forward and inference sessions retain their APIs. Architecture
configuration, parameter names and portable model/adapter weights are unchanged.

## Trainer checkpoints and random state

The dataset option participates in checkpoint identity. Use compact target fields
and a distinct stable `BatchForward` identity as shown above; the bindings reject
incompatible Trainer checkpoints before mutation. To change readout policy, start
a new Trainer run from compatible model/adapter weights. Default dense checkpoints
remain a separate regression gate.

Dropout before selection retains complete decoder execution. Dropout inside a
LoRA output projection sees fewer rows and can consume a different stream than
dense execution. Qualify stochastic trajectories and byte-identical resume within
each chosen policy. Checkpoint recomputation, token-normalized windows and
mid-epoch variable-batch resume use the existing Trainer contracts.

## Examples and qualification

```sh
mvn install
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=selected-readout
```

The small example trains checkpointed LoRA through compact targets, verifies
unchanged frozen weights, exact resume and adapter reload/merge/unmerge. CPU and
native Metal checks also cover full trainable tied weights, normalization variants,
invalid metadata, failure rollback, ignored windows and dense/selected gradients.

Measure whole updates before choosing the option for an application. Fully
supervised rows can pay gather overhead without reducing projected work. Real
pretrained qualification and the all-supervised control use separate cohorts,
CPU oracles, independent references, timing and untimed diagnostics. Keep PyTorch
verification-only. Mixed precision, offloading and QLoRA remain separate work.

The [qualification results and raw evidence](selected-readout-validation-2026-11-28.md)
record the real SmolLM2 dense/selected comparison and fully supervised control.
Reproduce both with `tools/qualify_selected_readout.py`; the
[pretrained consumer guide](pretrained-fine-tuning.md) lists its arguments.
