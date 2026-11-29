# Sequence batching validation — 2026-11-28

NNJava now offers context-preserving document packing, dynamic padding, stable
length buckets and padded input-token budgets through fluent builders. The
default packing policy and fixed-size loader metadata remain unchanged.
See the [API guide](sequence-batching.md).

## What the packing survey found

The declared fixture contains 16 training examples, 335 real input positions and
95 supervised targets; validation contains eight examples and 52 targets. It uses
the pinned SmolLM2 tokenizer, with observed IDs remapped to a compact vocabulary
of 256. Context length is 32. No pretrained weights are used in this new cohort.

| Policy | Training rows | Input slots | Padding | Canonical supervised contexts retained |
| --- | ---: | ---: | ---: | ---: |
| Unpacked (`NONE`) | 20 | 640 | 47.66% | 95/95 |
| Existing greedy (`FILL_ROWS`) | 11 | 352 | 4.83% | 19/95 |
| Context-preserving (`PRESERVE_CONTEXT`) | 12 | 384 | 12.76% | 95/95 |

Greedy packing may split a fragment to fill the remaining row, reducing its
available context. It remains a supported default, but that objective change
makes it unsuitable for an equivalent-context comparison. The opt-in preserving
policy packs canonical fragments without additional splitting. Long documents
still split at the configured context length.

## Qualification and measurement contract

The external Maven/JPMS consumer defines a two-block FP32 decoder with width 32,
feed-forward width 64, four query/two KV heads, tied embeddings, RoPE and RMSNorm.
It uses AdamW, clipping and 5% embedding/residual dropout. Each update accumulates
one complete shuffled corpus: exactly 95 supervised targets and 335 real input
positions. The three cohorts are unpacked fixed-width, context-preserving packed
fixed-width, and unpacked length-bucketed/token-budget batches. Batch size is
capped at four rows; the budget cohort caps `rows * width` at 64 and uses buckets
of 16. These are distinct stochastic training trajectories, each with its own CPU
oracle. Mathematical equivalence checks disable dropout at fixed weights.

Scalar/SIMD CPU and exact/throughput native Metal run with checkpointing disabled
or every two blocks. All 24 cases compare first/final gradients, weights, Adam
moments, random state and loader/progress. Every case resumes byte-identically
from update four. Exact-provider full checkpoints match CPU for each policy.
CPU/native tests additionally resume mid-epoch at optimizer-window boundaries,
exercise short tails and ignored batches, and reject mismatched policies before
mutation. Partially accumulated windows are not serialized.

The fixed accuracy gates remain exact FP32 bits for exact providers and
`3e-4 * max(1,abs(reference))` for throughput, with gradient relative L2 at most
0.003 and cosine at least 0.9999. The independent pinned PyTorch FP32 eager check
covers all 26,784 unique parameter gradients and logits in each cohort. It is
verification-only. Its existing reference bounds are unchanged.

Timing uses two fresh JVM forks per case, three warmup updates and five measured
updates each. Cohort/provider ordering reverses on the second fork. Separate
untimed diagnostic workers sample logical tensor payload and native memory at
backend boundaries. Timing includes materialization, optimization, epoch planning
and completion, excluding validation and archive IO.

## Results

The fixture retains all 95 canonical supervised contexts in every new cohort.
Packed preserving batches remove 40% of materialized slots and reduce five
microbatches to three. Budgeted batches use eight smaller microbatches. The table
averages epochs four through eight from both timing forks; padding is the mean
per-update fraction. Every row still processes 335 real input positions and 95
targets per update.

| Cohort | Mean input slots/update | Mean padding | Microbatches/update |
| --- | ---: | ---: | ---: |
| `unpacked-fixed` | 640.0 | 47.66% | 5 |
| `packed-preserve` | 384.0 | 12.76% | 3 |
| `unpacked-budget` | 396.6 | 15.52% | 8 |

Cells below show **median milliseconds / supervised targets per second**, from
ten samples per case. Host: Apple M4 Max, JDK 25.0.4; Vectrix 4.1.0 and DynamisGPU
1.14.1. These rates describe this configured decoder, not SmolLM2.

| Provider | Checkpoint blocks | Unpacked fixed | Packed preserving | Unpacked budget |
| --- | ---: | ---: | ---: | ---: |
| cpu-scalar | 0 | 62.61 / 1517 | 39.29 / 2418 | 49.63 / 1922 |
| cpu-scalar | 2 | 80.15 / 1185 | 51.40 / 1848 | 55.87 / 1700 |
| cpu-simd | 0 | 48.28 / 1969 | 34.26 / 2773 | 38.64 / 2459 |
| cpu-simd | 2 | 57.77 / 1644 | 36.86 / 2577 | 43.03 / 2209 |
| metal-exact | 0 | 56.79 / 1673 | 40.66 / 2336 | 69.42 / 1369 |
| metal-exact | 2 | 60.85 / 1561 | 44.53 / 2133 | 83.86 / 1133 |
| metal-throughput | 0 | 60.48 / 1571 | 46.67 / 2036 | 79.15 / 1200 |
| metal-throughput | 2 | 72.16 / 1317 | 59.65 / 1595 | 96.98 / 980 |

Ordinary exact Metal time falls 56.79→40.66 ms (28.4%) with preserving packing;
throughput falls 60.48→46.67 ms (22.8%). The improvement appears in both forks.
This is less padded/batched work for the same targets and contexts, not a kernel
improvement. Budgeting reduces CPU update time in this run, but adds Metal coordination
cost: ordinary exact/throughput time rises to 69.42/79.15 ms. Two forks establish
only a local measurement; scalar-budget fork medians vary 42.24–55.44 ms.

## Memory and measurement limits

Cells show **observed logical tensor peak / native used high-water, KiB**, in the
separate fourth-update diagnostic pass. Tensor payload excludes Java objects,
provider padding and scratch. Native memory is sampled at backend boundaries,
not continuously or across the entire driver.

| Metal provider | Checkpoint blocks | Unpacked fixed | Packed preserving | Unpacked budget |
| --- | ---: | ---: | ---: | ---: |
| metal-exact | 0 | 2393 / 2917 | 2284 / 2835 | 1418 / 1689 |
| metal-exact | 2 | 2417 / 2801 | 2401 / 2785 | 1402 / 1590 |
| metal-throughput | 0 | 2433 / 2750 | 2396 / 2714 | 1542 / 1727 |
| metal-throughput | 2 | 2465 / 2782 | 2401 / 2718 | 1490 / 1660 |

Ordinary token-budget logical peaks fall about 41% on exact Metal and 37% on
throughput versus unpacked fixed batches. The smaller per-batch cap buys memory
at higher Metal latency. Native reserved memory remains 128 MiB in all GPU cases;
the lower observed used/payload peaks do not imply a smaller pool reservation.
CPU logical peaks are also lower with budgets; full reports retain every mode.
This two-block fixture does not demonstrate a general recomputation memory gain.

## Regression and provenance

All 24 training cases and 240 timing samples passed. Maximum throughput gradient
relative L2 is 1.49e-5. The independent reference's worst logit absolute error is
5.53e-7 and worst full-gradient relative L2 is 1.39e-6. Dropout-disabled objective
and gradient comparisons also match across cohorts before training.

The separate **original pretrained SmolLM2** workflow passes all eight provider/
checkpoint cases, independent logits/adapter gradients, frozen-base checks,
portable adapters, merge/unmerge and byte-identical resume. All eight final full
checkpoint hashes equal the original golden results. Its model, vocabulary,
recipe, bounds and work remain unchanged; no new real-model speed claim is made.

Both full scalar/Metal and SIMD/Metal suites pass **481 tests** with zero skips;
**40 Python checks**, all external Maven examples and packaged CPU/Metal JPMS
consumers pass. Seventeen new Java tests cover planning, response/context masks,
weighted gradients, failures, checkpoint compatibility and native resume.

The clean measurement source is `c2b6c22`; the original regression source is
`259f830`, and the pre-implementation packing survey source is `5cd14e9`. Recorded
artifact/class/prepared hashes are verified unchanged during execution. Binaries
and tensor payloads are omitted from Git; their descriptors/hashes are retained.
See the [acceptance record](evidence/data-efficiency-2026-11-28/validation.json),
[measurement summary](evidence/data-efficiency-2026-11-28/measurement/summary.json),
[pretrained regression](evidence/data-efficiency-2026-11-28/pretrained-regression/summary.json),
[packing survey](evidence/data-efficiency-2026-11-28/packing-survey/prepared.json)
and [evidence checksums](evidence/data-efficiency-2026-11-28/files.sha256.json).

Reproduce using the [sequence batching guide](sequence-batching.md#reproduce-the-data-efficiency-measurement).

## Scope and next work

These numbers qualify a small configured decoder and a finite text fixture.
Padding reductions are data-utilization results, not kernel speedups or real-model
quality evidence. Token budgets bound padded input positions; they do not bound
quadratic attention memory. Dense masks and backend allocation overhead still
matter, and smaller batches can increase coordination cost.

The next bounded optimization batch profiles the full-vocabulary output head and
checkpoint IO before choosing an implementation. Unbounded streams, long-context
qualification, mixed precision, offloading and QLoRA remain separate roadmap work.
The original RC1 archive and longer Q4_0/FP16 inference release gate are unchanged.
