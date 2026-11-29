# Sequence packing and token-budget batches

`PackedTokenDataset` and `SupervisedTokenDataset` support explicit packing
policies and dynamic batch widths. `DataLoader` supplies deterministic length
buckets and padded input-token budgets through the usual Trainer/providers.

## Choose a packing policy

```java
var data = SupervisedTokenDataset.builder()
        .vocabularySize(vocabularySize).sequenceLength(128)
        .packing(TokenPacking.PRESERVE_CONTEXT)
        .example(promptIds, responseIds)
        .build();
```

- `NONE`: each document uses its own sequence-length fragments and padded rows.
- `FILL_ROWS`: greedily fill rows, splitting fragments when needed. This remains
  the default and the meaning of `packDocuments(true)`.
- `PRESERVE_CONTEXT`: pack the same fragments as `NONE`, without splitting them
  further to fill a row. Original-token loss masks, document attention isolation
  and fragment-local positions are preserved.

Long documents still split at `sequenceLength`; preserving context does not
extend the model context window. Padding queries attend only to themselves and
their labels use the ignore index. Existing `batch(context, ids)` calls keep
their original fixed shapes and packing behavior.

## Bound batch work

```java
var loader = DataLoader.builder(context, data)
        .batchSize(16)           // maximum rows
        .tokenBudget(1024)       // rows * longest selected input sequence
        .lengthBucketSize(64)    // stable sort within seeded ordering windows
        .shuffle(true).seed(123)
        .build();
```

Token budgets and length buckets enable dynamic padding. Use
`dynamicPadding(true)` alone to trim without sorting or a budget. Budget counts
input positions, including prompts/ignored targets; it does not count only
supervised labels or bound quadratic attention memory. Oversized rows fail at
construction instead of being truncated or silently emitted above budget.

The loader first applies its deterministic epoch shuffle, then stably sorts each
bucket by length. Equal lengths retain their shuffled order. Batches grow
greedily within both limits. All rows are emitted once per epoch unless
`dropLast(true)` is requested.

With budgets, `dropLast` retains budget-constrained internal batches and terminal
batches that cannot accept another row at their current padded width. It drops
only an incomplete terminal batch that could accept another such row. Without
budgets, the existing final-partial-batch rule is unchanged.

## Implement another sequence source

Applications can implement `SequenceDataset` with immutable positive
`sequenceLength(index)` metadata and `batch(context, ids, paddedLength)`.
Materialization must obey the supplied width and reject truncation. Planning
reads metadata without tensors; changed lengths are rejected before consuming
the affected batch.

Fixed-size `Dataset` implementations remain supported. Sequence options require
`SequenceDataset`; the loader does not guess lengths from padding values or loss
labels. It borrows the dataset; each build owns an independent ordering/cursor.

## Trainer and checkpoints

[Selected-position readout](selected-position-readout.md) compacts targets using
each materialized batch's actual width. It composes with these packing/batching
policies and keeps all input context. Enable the same fields for validation and
bind a distinct Trainer forward ID; input budgets continue to count input slots.

Trainer forms accumulation windows from the actual batch plan.
`remainingBatches()`, `consumedBatches()` and `batchesPerEpoch()` expose batch
counts; `state().cursor()` still counts consumed rows. Token-weighted
normalization, ignored windows and short epoch tails retain their semantics.

Variable-batch state binds the policy and complete length-metadata hash. Restore
reconstructs the seeded epoch plan and validates its cursor before changing
loader/model state. Sequence-loader checkpoint identities also bind the policy,
preventing older fixed-size Trainer readers from misinterpreting the new plan.
Existing seven-argument `State` construction and seven-key fixed-size metadata
remain supported and unchanged.

Resume remains at optimizer-window boundaries, including mid-epoch variable
positions. Failure inside a window restores its starting cursor/random state
when the existing Trainer recovery contract permits retry. This does not add
serialization of a partially accumulated window. Evaluation preserves the
current plan/cursor and module random state.

Regrouping can change optimizer windows and dropout trajectories. Compare
objectives with fixed weights/dropout disabled, then qualify training against a
CPU oracle for each cohort. Report real input positions, padded slots and
supervised targets separately; changed batching work is not a kernel speedup.

## Reproduce the data-efficiency measurement

After installing the library and building `examples/finetuning-consumer`, run:

```sh
python3 tools/survey_token_packing.py --model-dir /path/to/pinned-smollm2 \
  --output target/packing-survey
python3 tools/benchmark_data_efficiency.py \
  --survey target/packing-survey/prepared.json --output target/data-efficiency \
  --reference-python /path/to/pinned-reference-env/bin/python
```

The external JPMS consumer compares fixed-width unpacked data, context-preserving
packing and length-bucketed token budgets. Each update consumes one full corpus;
mathematical checks disable dropout, while training checks stochastic state and
byte-identical resume independently per cohort. Two timing forks have three
warmups/five samples each; allocation diagnostics run separately.

This fixture uses a small configured decoder and compact vocabulary derived from
the pinned tokenizer. It is a data-efficiency measurement. The separate
[real pretrained fine-tuning qualification](pretrained-fine-tuning.md) retains
the original SmolLM2 weights and full vocabulary. PyTorch remains verification-only.
