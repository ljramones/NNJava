# Activation checkpointing

Activation checkpointing trades additional forward work for less retained training
storage. NNJava implements FP32 recomputation on scalar/SIMD Vectrix CPU and native
Metal in both numerical modes, including packed documents, gradient accumulation,
dropout and LoRA with a frozen base. It uses the existing public numerical kernels.

## Configure a causal model

```java
var model = definition.build(context)
        .activationCheckpointing(ActivationCheckpointing.everyBlock());
// Or group adjacent blocks, with a shorter final segment:
model.activationCheckpointing(ActivationCheckpointing.segmentsOf(2));
// Bind a fresh Trainer after choosing the policy.
```

Imports are in `org.dynamisengine.nn.transformer`. The policy is disabled by
default. `disabled()` restores ordinary recording; `segmentsOf(n)` requires n>0.
Sizes beyond the block count select one complete decoder-stack region.
Mask/position tensors remain explicit dependencies, including BOOL document masks
and INT32 positions. A frozen embedding output does not need to require gradients:
selected trainable parameters inside a region also establish its gradient path.

When a gradient tape is active, each segment retains its boundary inputs and
parameter storage instead of its internal graph. Backward builds and consumes a
temporary graph for that segment. Embedding, embedding dropout, final normalization
and the output head retain their ordinary recording path. Calls without a tape,
including cached inference, use the ordinary forward path. Evaluation with a tape
can still compute gradients with dropout disabled.

Every block is recomputed once per recorded region during backward. Small segments
retain more boundaries but keep smaller temporary graphs. Large segments retain
fewer boundaries and rebuild larger graphs; a whole-stack segment may save little
peak memory. Choose using measurements for the actual model and batch size.
Recomputation does not reduce parameter or optimizer-slot storage, implement
offloading, or enable mixed-precision/quantized backward.

## Checkpoint another module region

For a reusable unary module:

```java
try (var tape = context.gradientTape();
     var predictions = Recomputation.forward(network, input);
     var loss = Losses.meanSquaredError(predictions, target)) {
    tape.backward(loss);
}
```

`Recomputation` is in `org.dynamisengine.nn.nn`. It borrows the module and inputs;
close the returned tensor and keep the module alive through backward. To describe
a region with several modules or non-floating inputs:

```java
var result = Recomputation.apply(List.of(block), List.of(hidden, allowed, positions),
        values -> block.forward(values.get(0), values.get(1), values.get(2)));
```

Declare **all modules used** and consume the callback's supplied tensor arguments.
Capture module references/configuration, not the original intermediate tensor
handles. The supplied handles have independent leaf identities during recomputation
and retain the original storage/layout, including strided views. Repeated boundary
aliases receive their summed contributions; shared parameter leaves are deduplicated.

Every mutable/random module field must participate in `trainingState()` and
`restoreTrainingState()`. The helper saves the pre-forward state, lets normal
forward advance it once, replays that state during backward, and restores the
current live state afterward. Reusing a dropout module in several regions therefore
does not consume extra random draws. A failed initial module forward restores its
pre-forward state. Structure, configuration and parameter bindings must remain
unchanged; callback IO, application randomness and other external side effects
are unsupported. A deterministic callback is part of the API contract.

Advanced integrations can call `GradientTape.checkpoint(boundaries, parameters,
forward)` directly. That lower-level API does not replay module state; the caller
must manage it and declare every captured FP32 parameter leaf, including frozen
dependencies. Undeclared trainable leaves discovered during recomputation are
rejected. Concurrent user tapes and higher-order differentiation remain unsupported.

## Gradients, mutation and failure behavior

Saved boundaries and parameters reject storage mutation and trainability changes
until the tape releases them. Temporary backward calculations return a local
vector-Jacobian product; they do not commit parameter gradients independently.
The outer tape combines contributions with the rest of the graph and existing
leaf gradients. A recomputation error therefore cannot leave an inner region's
partial contributions committed. Region state and borrowed handles are released
on normal and exceptional paths. An asynchronous provider failure still invalidates
the execution context; drain/close it and restore into a healthy context.

Different region groupings can change floating-point addition grouping for shared
parameters. Test numerical equivalence against an ordinary graph, then keep the
policy fixed for reproducible training. The decoder fixtures verify identical
FP32 gradients in the exercised scalar/SIMD/exact paths; throughput comparisons
retain their fixed end-to-end tolerance.

## Persistence and resume

Activation checkpointing is a **training execution policy**, separate from the
architecture definition and model-only state. Loading the same weights into a model
with another policy remains valid. `Module.trainingConfiguration()` exposes these
settings recursively for user-defined module containers.

Trainer metadata version 4 records a stable fingerprint of the training execution
configuration. Rebuild the same model/LoRA definition, trainability selection and
checkpointing policy **before** constructing the Trainer and restoring. Policy
mismatches fail before model/optimizer/loader mutation. Changing a bound model's
execution policy requires rebuilding its Trainer. Configure outside a tape with
no outstanding saved values.

Legacy v1/v2 Trainer metadata still requires an all-trainable model; v3 retains its
trainability checks. All three migrate only to the default, empty execution
configuration. A legacy run must first be resumed under its original policy.
Starting a different training execution policy is a new run using loaded model
weights, not an exact continuation of that checkpoint.

## Examples and measurements

```sh
mvn install
mvn -f nnjava-examples/pom.xml exec:java -Dexec.args=activation-checkpointing
```

The example runs response-only LoRA with recomputed blocks, verifies unchanged
frozen weights, adapter reload/merge/unmerge and byte-identical full resume. The
GPU-only external consumer also exercises checkpointed SFT/LoRA with the CPU
numerical backend absent.

The existing [training benchmark](gpu-training.md) accepts `--checkpoint-blocks`:

```sh
mvn -Pgpu,benchmarks,metal install
python3 tools/benchmark_training.py --output target/training-ordinary --blocks 8
python3 tools/benchmark_training.py --output target/training-recomputed --blocks 8 --checkpoint-blocks 2
```

Use identical dimensions, artifacts and initial-weight/corpus identities. Each
worker checks against **ordinary CPU execution without recomputation**, including
loss, gradients, weights, AdamW moments and dropout counters. Timing JVMs and
allocation/native-memory diagnostics are separate. The driver rejects mixed
execution policies within a cohort and never overwrites existing evidence.

Compare `observed_peak_logical_live_bytes` and allocation/operation counts from
the untimed passes as well as synchronized Trainer-step times. Logical bytes are
tensor payload, excluding backend scratch, provider padding and Java object
overhead. Native observations include the backend's visible workspace but are
owner-thread samples, not a guaranteed driver-wide peak. Small fixtures do not
establish large-model training memory or throughput.

The [2026-11-28 validation and measurements](activation-checkpointing-validation-2026-11-28.md)
record 441 passing Java tests per scalar/Metal and SIMD/Metal suite and matched
eight-block measurements. Two-block segments reduce observed peak live tensor
payload by 31–32%, with 13–14% more Metal step time on that fixture. Reserved native
pool memory stays unchanged. Raw reports and limitations accompany the results.
