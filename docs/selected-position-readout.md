# Selected-position vocabulary readout

Status: planned next implementation slice after the
[readout and checkpoint profiling batch](readout-and-checkpoint-costs-2026-11-28.md).
This is an opt-in library primitive for applications that train sparse targets.

## Motivation and boundaries

The current real-model fixture projects 64 positions per optimizer update across
49,152 classes but supervises only four targets. Its scalar/SIMD CPU readout has
material measured cost; Metal's projection cost is much smaller. Smaller logits
can also reduce activation payload at longer sequence lengths. Qualify actual
end-to-end gains independently on CPU and Metal before recommending this path.

Keep every original input token, attention mask and position through the decoder.
Unsupervised prompt tokens still provide context and can receive input gradients
from later supervised tokens. Select hidden rows only at the readout boundary.
Default dense forward, inference sessions and pretrained weight mappings retain
their behavior. This does not introduce QLoRA, mixed precision or chunked loss.

## Proposed module/API slice

Names below describe the intended surface and may be refined during implementation.

- `nnjava-transformer`: add an explicit `forwardSelected(tokens, allowed,
  positions, selectedRows)` returning FP32 `[N,vocabulary]`. INT32 `[N]` indexes
  address flattened `[batch,time]` rows. Validate context, type, rank, range and
  ordered unique indexes before stochastic/model execution. Use existing gather
  and deterministic scatter-add operations. Keep the full decoder and final
  normalization computation initially, selecting immediately before projection.
- `nnjava-data`: add an opt-in dataset builder option that emits
  `selected_indices` and `selected_labels` alongside existing dense fields.
  Construct these from already available host integer arrays during batch
  materialization. Index order is the original flattened row order, selecting
  exactly labels unequal to the configured ignore index. Dynamic padding must
  use actual batch width. Bind the option in checkpoint identity; defaults and
  their identities remain unchanged.
- `nnjava-training`: retain the generic Trainer and ordinary cross entropy.
  Applications bind `selected_labels` as target and pass `selected_indices` to
  the new model method in `BatchForward`. No transformer dependency is added to
  training or data, and no data dependency is added to transformer.
- `nnjava-examples` and the external pretrained consumer: provide fluent binding
  examples with a new stable forward identity. Both training and validation
  datasets enable the same target fields. Empty selections are ignored by Trainer
  before forward; the direct model method can require a positive selection.

This composition keeps target weighting explicit and avoids extra label downloads
to discover selected positions during GPU execution. Host integer metadata
preparation is not numerical CPU fallback. Device capability checks must fail
explicitly where gather/backward is unavailable; do not silently use a CPU backend.

## Correctness and persistence gates

Compare dense and selected objectives at identical weights, with dropout disabled:
prompt/response masks, document isolation, fragment boundaries, ignored padding,
variable widths, batch sizes, tails and all-ignored batches. Verify all trainable
gradients, including tied embedding/readout accumulation and frozen-base LoRA.
Invalid selections must not consume random state or mutate leaves.

Retain dropout/recomputation replay, token-normalized accumulation, moments,
evaluation cursor preservation and byte-identical resume within each policy.
The existing default dense checkpoints must retain their original hashes. A
selected consumer uses distinct target fields, dataset identity and forward ID;
it must reject incompatible Trainer checkpoints before mutation while accepting
the same portable architecture/weights.

Use the independent pinned FP32 reference for logits at selected positions and
full parameter/factor gradients. Preserve exact CPU/Metal equality for each
execution recipe and existing throughput bounds. Do not widen gates to absorb a
new reduction order. Cover output-weight training as well as frozen projections;
an inference-only gather check does not establish training correctness.

## Measurements and follow-up

Run a separate selected-target cohort with the same original pretrained model,
initialization, corpus and eight-update recipe. Keep default dense qualification
as a regression. Use two fresh timing forks with three warmups/five measured
updates, and separate untimed diagnostics. Report target counts, projected rows,
logit/gradient payloads, transfer calls, allocations, tensor/native peaks and
whole-update latency. Retain independent provenance and CPU oracles as needed.

An all-supervised corpus may gain nothing and pay gather overhead; qualify it as
a control. Full-parameter, long-context and larger-corpus performance remain
separate evidence. Base-fingerprint reuse and adapter-bound resumable archives
are later persistence work requiring explicit mutation/identity contracts.
