# Readout and checkpoint IO costs — 2026-11-28

Profiling identified per-value checkpoint IO as a major persistence cost.
Version-1 tensor payloads now use block IO, preserving every serialized byte.
The original SmolLM2 model, training recipe, GPU kernels and accuracy gates remain
unchanged. Readout profiling also informs the [next selected-position design](selected-position-readout.md).

## Workload and attribution

The workload uses the original SmolLM2-135M FP32 LoRA qualification: width 576, vocabulary
49,152, sequence length 32, batch size one, two microbatches/update and eight
updates, with response loss masks and dropout. This projects 64 positions but
supervises four targets per update. Applications still own the model/data recipe.

The external JPMS cost consumer runs scalar/SIMD CPU and exact/throughput Metal,
with checkpointing disabled or every two blocks, twice in fresh JVMs. Each worker
checks first/final adapter gradients, weights, Adam moments and random state
against the original CPU oracle. It profiles update four after three ordinary
warmups, then completes the original trajectory. Frozen base checks remain active.

Each active backend completion is awaited to attribute readout GEMMs and
cross-entropy forward/backward separately. This **serialized diagnostic pass**
changes scheduling and its total latency; its buckets are not fractions of an
ordinary training update. In particular, thousands of small synchronized calls
inflate the Metal diagnostic wall time. No new ordinary training-speed claim is
derived from this pass.

Values are median **milliseconds** from two diagnostic updates per case.

| Provider | Checkpoint blocks | Readout forward | Readout input backward | CE forward/backward | Serialized update |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu-scalar | 0 | 511.40 | 764.40 | 8.47 / 8.69 | 5900.86 |
| cpu-scalar | 2 | 508.52 | 753.52 | 8.38 / 8.37 | 7963.07 |
| cpu-simd | 0 | 73.14 | 327.89 | 8.12 / 8.16 | 1724.41 |
| cpu-simd | 2 | 72.82 | 330.18 | 8.22 / 8.22 | 2158.58 |
| metal-exact | 0 | 6.19 | 10.71 | 1.30 / 2.74 | 1163.29 |
| metal-exact | 2 | 6.17 | 10.65 | 1.36 / 1.43 | 1492.93 |
| metal-throughput | 0 | 1.96 | 5.25 | 1.00 / 2.35 | 1293.16 |
| metal-throughput | 2 | 2.26 | 6.08 | 0.95 / 2.51 | 1709.24 |

Scalar/SIMD CPU readout forward plus input backward costs about 1,276/401 ms in
this pass; exact/throughput Metal costs about 17/7 ms. These absolute diagnostic
costs motivate an opt-in selected-position experiment, especially for CPU and
longer-context activation payloads. They do not establish the gain of an
unimplemented sparse projection or identify ordinary scheduling overhead's share.

## Persistence experiment

An ordinary CPU run produces the original step-eight full checkpoint, SHA-256
`744de6ba00ca3986aaa2de472527da19cafbf6743f091eef5ec8475eaecb638f`.
Its size is **541,025,469 bytes**. Independent CPU/exact-Metal/throughput-Metal
workers restore that file, then measure model capture, optimizer capture,
archive serialization, archive parsing, state application, public Trainer
save/restore and adapter save including its complete base fingerprint.

These are separate, overlapping experiments: do not sum their durations.
Each iteration verifies unchanged full archive bytes and base identity after its
stages complete.
One discarded warmup precedes three samples per worker. The paired comparison
has two forks, baseline→candidate in the first and candidate→baseline in the
second, using preserved baseline jars/classes and identical consumer bytecode.
Each provider/implementation therefore has six samples. GC deltas are recorded.

The filesystem cache is warmed; writes use buffered atomic replacement without
fsync. These are application IO timings, not physical-disk or durability results.
Transfer counters are captured inside each stage without per-operation fences;
their host-call timings are not GPU completion timings. Stage completion is
synchronized before stopping its clock.

Cells show **baseline → candidate median milliseconds** from the paired runs.

| Stage | CPU scalar | Metal exact | Metal throughput |
| --- | ---: | ---: | ---: |
| model_capture | 237.35 → 239.96 | 419.13 → 428.11 | 429.88 → 411.95 |
| optimizer_capture | 1.07 → 1.07 | 33.36 → 30.45 | 33.06 → 34.59 |
| archive_write | 877.13 → 240.47 | 889.13 → 265.31 | 883.89 → 226.64 |
| archive_read | 1272.56 → 170.27 | 1245.29 → 147.50 | 1242.52 → 141.44 |
| state_apply | 523.09 → 500.19 | 126.12 → 123.90 | 124.44 → 121.13 |
| trainer_restore | 1770.65 → 676.05 | 1374.29 → 274.16 | 1363.80 → 272.91 |
| adapter_save | 711.76 → 710.50 | 909.12 → 898.68 | 899.23 → 900.51 |
| trainer_save | 1120.50 → 482.79 | 1346.58 → 716.71 | 1326.59 → 667.74 |

Serialization falls **70–74%** and parsing **87–89%** across providers. Public
Trainer save falls **47–57%**, and restore **62–80%**. The direction is retained in
both forks. Exact Metal write medians vary 284→230 ms between candidate forks,
but remain well below the approximately 889-ms baseline; raw samples and GC deltas
are retained rather than treating these local measurements as universal bounds.

Capture, state application and adapter fingerprinting were not optimized.
Backend call/transfer element counts are identical for every stage, provider and
implementation. Full-base adapter fingerprinting remains about 711 ms on CPU and
900 ms on Metal. A smaller adapter file does not avoid its explicit base-identity
work; no fingerprint check is skipped or cached.

## Implementation and compatibility

The private `StateArchive` codec converts tensor payloads in one **64 KiB**
big-endian buffer per archive, shared across model and auxiliary tensors. CRC32
now consumes blocks instead of one scalar at a time. Header/version, sorted
names, shapes/dtypes, modified-UTF strings, aliases, counters, checksum coverage,
footer, trailing-data rejection and temporary-file/atomic-replacement behavior
are unchanged. No public API or file-format version changes.

FP32 writes retain `Float.floatToIntBits` NaN canonicalization. FP16/BF16 remain
raw shorts; BOOL reads retain the legacy rule that any nonzero byte is true.
Existing defensive snapshot copies and full checkpoint contents remain intact;
the optimization adds a bounded scratch buffer, not a streaming model snapshot,
new compression policy or trusted fingerprint cache.

The independently generated 524,612-byte legacy fixture crosses block boundaries
in all five storage types and covers all 65,536 raw FP16/BF16 bit patterns,
FP32 NaNs/infinities/subnormals/signed zero, INT32 wraparound, BOOL, empty/scalar
tensors, Unicode metadata, aliases and auxiliary state. Five tests check exact
bytes, noncanonical producer NaNs, nonzero BOOL encodings, checksum/truncation
failures and preservation of an existing destination on a rejected write.
The fixture and tests passed with the old codec before the implementation changed.

## Validation and provenance

Both complete scalar/Metal and SIMD/Metal suites pass **486 tests**, with no
failures or skips. **47 Python checks**, all external Maven examples and packaged
CPU/Metal JPMS consumers pass. All eight original pretrained provider/policy cases
retain their original full-checkpoint hashes, independent logits/factor-gradient
checks, frozen-base identity, adapter portability and merge/unmerge behavior.

The baseline profiling/artifact source is `bb51634`; the independent compatibility
fixture is committed in `440c854`. The optimized code, pretrained regression and
paired IO source are `575580b`, recorded clean before each run. JDK 25.0.4,
Vectrix 4.1.0 and DynamisGPU 1.14.1 remain pinned. Runtime jars, consumer classes
and original oracle/seed inputs are hash-checked across measurements. The paired
IO run also hash-checks its orchestration programs.
Binary model/checkpoint/runtime payloads are omitted from Git; recorded SHA-256
values and descriptors remain in the evidence.

See the [acceptance record](evidence/readout-and-checkpoint-costs-2026-11-28/validation.json),
[readout/baseline summary](evidence/readout-and-checkpoint-costs-2026-11-28/profile-baseline/summary.json),
[paired IO summary](evidence/readout-and-checkpoint-costs-2026-11-28/paired-io/summary.json),
[original pretrained regression](evidence/readout-and-checkpoint-costs-2026-11-28/pretrained-regression/summary.json)
and [all evidence checksums](evidence/readout-and-checkpoint-costs-2026-11-28/files.sha256.json).

To reproduce, run `tools/profile_training_costs.py --qualification-dir <accepted>
--model-dir <pinned-assets> --output <new-dir>` on the original eight-case recipe.
Preserve baseline jars/classes with `tools/snapshot_finetuning_baseline.py` before
installing the optimization. Run the profiler with `--mode io --seed <baseline>/seed/seed.nnj
--baseline-artifacts <saved-jars>`, using another new output directory. Existing
evidence is never overwritten. The profiler's `--help` lists complete arguments.

## Next bounded work

The [selected-position plan](selected-position-readout.md) adds explicit selection
at the vocabulary projection boundary while retaining all input context, token
weighting, deterministic scatter gradients and default dense checkpoints. Measure
its complete update time and memory independently on CPU and Metal; all-supervised
data is an important control because gathering can add overhead.

Base-fingerprint reuse, adapter-bound resumable archives, chunked loss, mixed
precision, offloading and full-parameter large-model qualification remain separate
work. The original RC1 ZIP is unchanged, and the longer Q4_0/FP16 inference gate
remains open. The current dependency pins stay Vectrix 4.1.0/DynamisGPU 1.14.1.
