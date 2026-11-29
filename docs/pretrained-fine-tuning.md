# Real pretrained-model LoRA qualification

The external `examples/finetuning-consumer` application exercises actual
HuggingFaceTB/SmolLM2-135M weights through public NNJava APIs: local checkpoint
loading, tokenization, response-only data, LoRA, activation checkpointing,
evaluation, adapter portability and full training resume. Production modules do
not depend on this application or its data recipe.

The baseline remains Java 25, Vectrix 4.1.0 and DynamisGPU 1.14.1. Training uses
FP32 parameters/activations; published BF16 checkpoint values expand to FP32.
The 30-layer, width-576 decoder retains its full 49,152-token vocabulary, GQA,
RoPE and tied readout. This is LoRA adaptation of real pretrained weights;
quantized backward, mixed-precision training and full-parameter large-model
pretraining retain separate qualification.

The [2026-11-28 qualification results](pretrained-fine-tuning-validation-2026-11-28.md)
record all eight CPU/Metal provider/policy cases, independent PyTorch verification
and controlled timing/memory measurements. Exact Metal reaches a 308-ms median
update on the declared fixture. [Readback batching](gradient-readback-batching-validation-2026-11-28.md)
now reduces complete-update downloads 372→15 and ordinary exact Metal time to
264 ms in matched comparisons. [Call-scoped batched GEMM scratch reuse](matrix-scratch-reuse-validation-2026-11-28.md)
now cuts throughput device allocation requests 35.7%/36.3% for ordinary/checkpointed
updates; timing differences are small. The [next optimization plan](training-optimization-next.md)
now includes [context-preserving packing and length/token-budget batches](data-efficiency-validation-2026-11-28.md)
on a separately declared small-decoder cohort. The original pretrained checkpoint
and independent-reference gates remain unchanged.

[Readout and checkpoint-cost measurements](readout-and-checkpoint-costs-2026-11-28.md)
now qualify block archive IO with unchanged original checkpoint hashes. The
readout attribution pass synchronizes operations and does not establish ordinary
step-time percentages; [selected-position projection](selected-position-readout.md)
is a planned follow-on.

## Reproduce

Acquire or verify the pinned local assets using the existing manifest:

```sh
python3 tools/pretrained/fetch_smollm2.py --verify-only /tmp/nnjava-smollm2-validation
mvn -Pgpu,benchmarks,metal install
mvn -f examples/pom.xml -Pgpu verify
python3 tools/verify_module_consumers.py --gpu-metal
python3 tools/qualify_pretrained_finetuning.py \
  --model-dir /tmp/nnjava-smollm2-validation \
  --output target/pretrained-finetuning
```

For an initial correctness-only run, add `--qualification-only`. Variants default
to `cpu-scalar,cpu-simd,metal-exact,metal-throughput`; `--policies 0,2` compares
ordinary execution with two-block recomputation segments. The driver verifies
asset hashes, launches fresh JPMS JVMs, and refuses nonempty output directories.
It records source identity, consumer-class/artifact hashes, commands and logs.
Artifacts must remain unchanged through the run.
Add `--reference-python /path/to/pinned-reference-env/bin/python` to include the
independent check in the same run before timing workers start. Its dependency
versions must match the existing reference requirements.
An interrupted run can retain accepted Java work with
`--reuse-qualification ORIGINAL_OUTPUT --output NEW_EMPTY_OUTPUT`. Reuse checks
the exact Java artifact/class hashes, data, manifest, recipe and payload identity;
it preserves the original source/command provenance separately and runs new
independent/timing/diagnostic phases. Existing evidence is never overwritten.

For opt-in selected-position projection, add `--selected-targets`; it creates a
distinct prepared recipe, compact target fields and Trainer binding. The
[selected-position guide](selected-position-readout.md) explains the public API.
To qualify and alternate dense/selected timing on the same real weights and
fixture, including an independent fully supervised small-decoder control, run:

```sh
python3 tools/qualify_selected_readout.py \
  --model-dir /tmp/nnjava-smollm2-validation \
  --reference-python /path/to/pinned-reference-env/bin/python \
  --output target/selected-readout-comparison
```

This driver retains the original dense checkpoint hashes and assigns each policy
its own CPU oracle. It checks initial/final independent references before timing;
`--qualification-only` omits measurements. The [results and evidence](selected-readout-validation-2026-11-28.md)
keep projected rows, decoder inputs and supervised targets separate.

For a matched optimization comparison, preserve the accepted baseline **before**
installing changed artifacts, then pass its snapshot to the new qualification:

```sh
python3 tools/snapshot_finetuning_baseline.py \
  --summary target/pretrained-finetuning/summary.json \
  --output target/finetuning-baseline-artifacts
# Build/install the candidate and verify external consumers, then:
python3 tools/qualify_pretrained_finetuning.py \
  --model-dir /tmp/nnjava-smollm2-validation \
  --baseline-artifacts target/finetuning-baseline-artifacts \
  --output target/pretrained-finetuning-comparison \
  --reference-python /path/to/pinned-reference-env/bin/python
```

The snapshot verifies and copies original jars and consumer classes. Comparison
requires the same consumer, dataset, manifest and prepared initialization/recipe,
and matching final full-checkpoint hashes for every requested provider/policy.
Each cohort alternates baseline/candidate timing JVMs, reversing their order in
the second fork. Separate diagnostic JVMs measure both implementations. Reports
prefix original cohorts with `baseline-`, retain each source/artifact identity,
and reject artifact changes during the run. This comparison deliberately targets
optimizations that preserve final checkpoint bytes; mathematical changes need a
separate acceptance design.

The external consumer compiles against the BOM and public pretrained, tokenizer,
training and IO modules. Its module declaration requires no concrete numerical
backend. GPU worker graphs explicitly omit `nnjava-backend-vectrix`; the presence
of that provider/module fails the run. The CPU preparation/reference phases are
separate processes, with explicit CPU dependencies.

## Fixed qualification recipe

Defaults are rank 4, alpha 8, adapter dropout .05, seed 42 and query/value targets
in all 30 decoder blocks: 230,400 trainable values. Every base parameter freezes,
including the shared embedding/readout leaf. Preparation uses Vectrix CPU normal
initialization for A and zero B, then writes an adapter-only artifact bound to the
exact base fingerprint. GPU workers load both factors into zero storage; they
invoke no CPU initializer or numerical fallback.

AdamW uses rate .003, epsilon `1e-4`, decay .01, global clipping at 1, batch size 1
and accumulation 2. The default trajectory is eight updates with deterministic
shuffle seed 123. Sequence length defaults to 32. Builders reject examples that
would require another context fragment, making this a bounded qualification task.

The [original fixture](../tools/pretrained/finetuning-fixture.json) contains eight
training and four validation Java yes/no questions with distinct prompts/IDs.
The application supplies its text format and explicitly inserts the model's BOS
and EOS. Only response/EOS tokens contribute to loss: 16 supervised training
tokens and 8 validation tokens, with four supervised targets per optimizer update.
Preparation records the actual token vectors, split identities and padding ratio.
This small fixture checks the complete adaptation pipeline; its perplexity is
not a general language-model quality score or benchmark of Java reasoning.
Applications can supply another file with the same explicit schema via `--data`.

## Correctness gates

The ordinary scalar CPU trajectory supplies portable first/final snapshots of
adapter weights, gradients, optimizer moments/counters and module random state.
Verification compares each requested numerical mode and recomputation policy.
CPU/SIMD/Metal exact checks FP32 bits; throughput retains
`abs(actual-reference) <= 3e-4 * max(1,abs(reference))`, plus relative L2 <= .003
and cosine >= .9999 for nontrivial gradient tensors. Bounds are fixed in the
consumer and validator, not supplied by a report.

Every complete qualification checks:

- Finite training/validation loss and response-only perplexity; training fixture
  loss must decrease. Validation changes are reported without assuming improvement.
- No base gradients and an unchanged SHA-256 identity of all base FP32 bits,
  configuration, names, shapes and aliases.
- A full mid-run checkpoint, uninterrupted continuation and a fresh restored run
  whose final archives match byte for byte. Exact providers also require matching
  final archive hashes across CPU/Metal for the same execution policy.
- Adapter-only reload, CPU-trained adapter portability, merge logits within the
  existing FP32 inference bound, and bit-exact unmerge/base restoration.
- Complete tensor cleanup on context closure and the intended provider graph.

Full checkpoints are approximately 541 MB and include frozen base tensors.
They are deleted after verification/hashing; adapter artifacts and reference
snapshots remain in the requested output directory. Full checkpoint save/restore
and adapter fingerprinting times are recorded separately from training timings.
Buffered archive IO preserves version-1 bytes, CRC and atomic replacement;
regressions include a legacy fixture crossing the 64-KiB buffer boundary.

## Independent mathematical reference

The CPU run exports final adapter weights, evaluation-mode logits and **unclipped**
A/B gradients for a declared example. The separate reference script loads the
same base checkpoint into the pinned FP32 eager PyTorch stack and applies those
adapter factors. Dropout is disabled for this mathematical comparison; the Java
training/resume checks exercise the configured dropout streams.

```sh
/path/to/pinned-reference-env/bin/python tools/pretrained/generate_finetuning_reference.py \
  --model-dir /tmp/nnjava-smollm2-validation \
  --prepared target/pretrained-finetuning/prepare/prepared.json \
  --reference-dir target/pretrained-finetuning/reference \
  --output target/pretrained-finetuning/independent-pytorch.json
```

The environment must match [reference requirements](../tools/pretrained/reference-requirements.txt).
All vocabulary logits use the established `.003 + .0003 * abs(reference)` bound.
Gradients additionally require relative L2 <= .01 and cosine >= .9999, alongside
their absolute bound. PyTorch remains a verification dependency only.

## Timing, memory and interpretation

By default each variant/policy runs in two timing JVMs, with three warmups and
five measured complete Trainer updates. A separate diagnostic JVM measures one
update after warmup. Loading, CPU preparation/reference creation, checkpoint IO,
fingerprinting, evaluation and reference snapshots are outside timed updates.

Update metrics come from Trainer's **STEP callback**, not the cumulative epoch
evaluation in `fit()`'s result. Reports distinguish supervised targets from
processed input slots. The default batch processes 64 padded slots per update
but supervises four response/EOS targets; those rates have different meanings.

Untimed diagnostics count logical allocations, kernel calls, updates and host
transfers, and sample native memory at public backend boundaries. Tensor payload
peaks exclude Java objects, provider padding and backend scratch. Native samples
can miss internal transient peaks and do not establish driver-wide usage.
Reserved GPU pool memory may remain unchanged when live tensors decrease.
Untimed Metal workers also wrap the supplied device, queue and encoder interfaces
to count allocation requests/bytes, submissions, dispatches and copies, with their
calling backend operation. These are API requests rather than physical driver
allocations; runtime-internal calls that bypass those interfaces are excluded.
Diagnostic proxies never run in timing workers.
Use these measured limits to select subsequent optimization work; do not infer
large-corpus throughput or memory capacity from the tiny qualification recipe.
