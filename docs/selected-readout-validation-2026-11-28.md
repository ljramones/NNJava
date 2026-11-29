# Selected-position readout validation — 2026-11-28

NNJava now supports opt-in compact target fields and FP32 vocabulary projection
at selected token positions. Full decoder context and final normalization remain
unchanged. The [API guide](selected-position-readout.md) describes construction,
ownership, checkpoint bindings and the runnable `selected-readout` example.

## Real pretrained comparison

Both cohorts use the same original SmolLM2-135M weights, tokenizer, text fixture,
initial LoRA, eight updates, AdamW/clipping, dropout and validation split. Each
update consumes two microbatches of 32 input positions and supervises four
targets. Dense readout projects 64 positions; selected readout projects four.
It does not remove prompt tokens or alter causal attention/positions.

Per microbatch, logical logits shrink from 32×49,152 FP32 values to 2×49,152:
6,291,456→393,216 bytes. Across an update that is 12,582,912→786,432 cumulative
logit payload bytes. This is projected work, not simultaneous resident memory;
the decoder, frozen weights, optimizer and provider workspace have separate costs.

Scalar/SIMD CPU and exact/throughput Metal each run with checkpointing disabled
or every two blocks. Each readout cohort has its own ordinary CPU oracle. All
cases check gradients, weights, moments, random state, validation, frozen-base
identity, portable adapters, merge/unmerge and byte-identical resume. Default
dense results must retain all eight original full-checkpoint hashes.

Independent FP32 PyTorch checks cover logits and all 230,400 LoRA factor-gradient
values at initialization and after training. Initial dense/selected comparisons
also use identical adapter bytes, original response-mask indexes and the same
weights/context. Exact CPU/Metal equality within each policy and existing
throughput/reference bounds remain unchanged. PyTorch is verification-only.

## Timing and diagnostics

Qualification cohorts may run concurrently; timing and diagnostics are sequential.
Two fresh JVM forks per case use three warmup updates and five measured updates.
Dense→selected pairs run in the first fork and selected→dense in the second;
provider/policy group ordering reverses too. Timed workers compare their losses
and final state to their own oracle. Separate untimed workers collect allocation,
transfer, logical tensor and native memory observations.

Timing includes data materialization, forward/backward, optimization, metrics and
completion. It excludes model loading, independent-reference work and checkpoint
IO. Every sample binds actual target, input-slot and projected-position counts;
a changed work count cannot silently enter another cohort's rate. Host: Apple
M4 Max, JDK 25.0.4, Vectrix 4.1.0 and DynamisGPU 1.14.1. Cells show median
milliseconds / supervised targets per second from ten samples. A negative
step-time change is faster; a positive change is slower. These are training
updates, separate from inference token-generation rates.

| Provider | Checkpoint blocks | Dense ms / targets/s | Selected ms / targets/s | Step-time change |
| --- | ---: | ---: | ---: | ---: |
| cpu-scalar | 0 | 5904.48 / 0.68 | 4920.80 / 0.81 | -16.7% |
| cpu-scalar | 2 | 7994.61 / 0.50 | 7026.48 / 0.57 | -12.1% |
| cpu-simd | 0 | 1715.66 / 2.33 | 1537.86 / 2.60 | -10.4% |
| cpu-simd | 2 | 2160.55 / 1.85 | 1987.38 / 2.01 | -8.0% |
| metal-exact | 0 | 259.83 / 15.42 | 250.28 / 16.11 | -3.7% |
| metal-exact | 2 | 322.98 / 12.41 | 334.27 / 11.97 | +3.5% |
| metal-throughput | 0 | 343.88 / 11.63 | 342.55 / 11.68 | -0.4% |
| metal-throughput | 2 | 412.88 / 9.69 | 414.68 / 9.65 | +0.4% |

Ordinary scalar/SIMD CPU update latency falls **16.7%/10.4%**; with
recomputation it falls **12.1%/8.0%**. Both CPU forks retain the improvement.
This removes vocabulary work for the same inputs/targets, rather than improving
a mathematical kernel or qualifying larger-corpus training.

Metal does not show a consistent gain across forks. Ordinary exact fork medians
are dense 274.34/240.70 ms versus selected 275.97/225.72 ms. With recomputation,
they are dense 302.32/340.79 ms versus selected 342.12/325.88 ms. The pooled
exact medians therefore hide substantial fork variation and opposing directions.
Throughput-mode changes are below 0.5% in either policy. Keep dense readout for
this Metal workload unless an application's own measurements justify selection;
these two forks do not establish a GPU speedup.

## Memory and call observations

Cells show observed logical tensor peak / sampled native used high-water in MiB
from separate fourth-update diagnostic workers. Tensor payload excludes Java
objects, provider padding and scratch. Native memory is sampled at backend
boundaries; it is not a continuous driver-wide peak. Lower logit payload does not
imply an equal reduction in model memory or reserved pool capacity.

| Metal provider | Checkpoint blocks | Dense tensor / native used, MiB | Selected tensor / native used, MiB |
| --- | ---: | ---: | ---: |
| metal-exact | 0 | 599.87 / 628.55 | 588.49 / 590.73 |
| metal-exact | 2 | 533.20 / 560.56 | 525.37 / 526.68 |
| metal-throughput | 0 | 599.21 / 622.22 | 587.01 / 587.24 |
| metal-throughput | 2 | 532.90 / 554.22 | 525.58 / 525.60 |

Ordinary scalar CPU logical peaks fall 595.67→585.58 MiB. Metal logical peaks
fall about 7–12 MiB, while sampled native used peaks fall about 29–38 MiB.
Reserved native capacity falls 748→684 MiB for ordinary execution in both modes
and 684→620 MiB for checkpointed exact execution; checkpointed throughput stays
at 620 MiB. These pool-sized changes are observations from this pass.

Ordinary tensor allocations rise 8,099→8,107, and gather/scatter calls each rise
by two. Metadata validation raises download calls 15→17, although downloaded
bytes fall 1,264→1,040 because compact accuracy outputs are smaller. Uploads rise
190→194 calls and 68,584→68,616 bytes. Reduced projected work therefore coexists
with additional calls; counters alone do not attribute overlapped wall time.

## All-supervised control and full-parameter gradients

The separate control defines a two-block width-32, FFN-64, vocabulary-256 tied
decoder with 5% embedding/residual dropout. Eight synthetic documents supply
exactly 32 input/target pairs each; there is no padding or ignored target. Every
update covers the full corpus: 256 input slots, targets and projected positions
in both modes. This control does not use pretrained weights or measure model quality.

Each mode has a CPU oracle, complete training/resume checks across four providers,
an independent initial-weight check of all 26,784 unique parameter gradients,
two timing forks and separate diagnostics. This control disables checkpointing;
the real-model comparison above covers both checkpoint policies. Output-weight
and tied embedding gradients are trained, in addition to the frozen readout/LoRA
case in the real-model workload.

| Provider | Dense ms | Selected ms | Step-time change |
| --- | ---: | ---: | ---: |
| cpu-scalar | 28.50 | 28.53 | +0.1% |
| cpu-simd | 23.03 | 24.07 | +4.5% |
| metal-exact | 32.11 | 33.71 | +5.0% |
| metal-throughput | 37.04 | 38.58 | +4.2% |

All-supervised selection reduces no projected work. Scalar CPU differences vary
in direction across forks; SIMD and both Metal modes pay measurable overhead in
this control. Use the ordinary dense path for this case. Its compact vocabulary
and small model make these overhead magnitudes specific to this control.

## API and persistence acceptance

Dataset builders keep original dense fields, adding INT32 `selected_indices` and
`selected_labels` only with `.selectedTargets(true)`. Compaction uses actual
batch width after padding and preserves original-token masks, fragments and
document isolation. Input token budgets remain independent of supervised count.

`forwardSelected` validates nonempty, ordered unique INT32 indexes before
stochastic execution, gathers normalized hidden rows through existing numerical
operations and returns `[N,vocabulary]`. Gather backward uses deterministic
scatter-add. It adds no shader, floating atomics, generic Trainer dependency or
implicit CPU numerical fallback. Frozen quantized inference models remain outside
the FP32 method's contract.

Model architecture/weight files and default dense identities are unchanged.
Selected Trainer runs bind different dataset identities, target fields and stable
forward IDs. Incompatible Trainer restores fail before mutation; compatible
model/adapter weights remain portable. Dropout inside an adapted output head can
consume different streams after compaction, so stochastic resume is qualified
within each chosen policy.

CPU/native tests cover tied/untied readouts, full parameters and LoRA including
an adapted output head, normalization variants, dynamic widths, short tails,
mid-epoch resume, all-ignored selections, invalid metadata, capability failures
and rollback after a failed selected forward. Prompt-only embeddings retain
context gradients. No partially accumulated window is serialized.

## Evidence and scope

All **24 training cases, 240 timing samples and 24 separate diagnostic workers**
passed. Initial dense/selected supervised logits, loss and all 230,400 factor
gradient values match exactly. Final independent references retain the original
bounds; worst real-model gradient relative L2 against PyTorch is 0.001513, and
worst throughput gradient relative L2 against its Java CPU oracle is 0.001085.
The small control's independent full-gradient relative L2 is 1.17e-6. All eight
original dense full-checkpoint hashes are preserved.

Both full scalar/Metal and SIMD/Metal suites pass **501 tests**, with no failures,
errors or skips. Fifteen additions cover eleven CPU cases, three native cases
and the example. **52 Python checks**, all default external Maven examples and
packaged CPU/Metal JPMS consumers pass.

Library implementation is committed in `cd867f6`; qualification tooling in
`521cd00`. The final clean measurement source is `e4d9f11`. A preflight exposed
a report conversion bug: a double loss average serialized to JSON was rounded
directly from parsed BigDecimal to float, giving a one-ULP false failure.
Restoring double precision before the existing float comparison corrects it.
No numerical operation or accuracy gate changed. The retained failure record
and fresh complete accepted run keep that correction reviewable.

Runtime jars, consumer classes, orchestration programs and prepared inputs are
hash-bound; artifacts are checked unchanged at completion. Weight/checkpoint and
raw float binaries are omitted from Git, with their descriptors/hashes retained.
See the [acceptance record](evidence/selected-readout-2026-11-28/validation.json),
[complete measurement summary](evidence/selected-readout-2026-11-28/measurement/summary.json)
and [evidence checksums](evidence/selected-readout-2026-11-28/files.sha256.json).

Reproduce with `tools/qualify_selected_readout.py --model-dir <pinned-assets>
--reference-python <pinned-env>/bin/python --output <new-empty-directory>` after
building/installing and compiling the external consumer. The
[pretrained consumer guide](pretrained-fine-tuning.md) lists setup commands.

The results apply to these declared FP32 workloads and the recorded hardware.
Long-context, large-corpus and full-parameter real-model training retain separate
qualification. Chunked loss, mixed precision, QLoRA and offloading are not supplied
by selecting readout positions. The original RC1 ZIP, dependency pins and longer
Q4_0/FP16 inference gate remain unchanged.
