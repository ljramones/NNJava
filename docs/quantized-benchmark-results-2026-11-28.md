# Quantized SmolLM2 measurements — 2026-11-28

The controlled comparison uses pinned SmolLM2-135M, 30 distinct decoder layers,
tied readout, Apple M4 Max, Java 25.0.4, **Vectrix 4.1.0** and **DynamisGPU 1.14.1**.
Source `395c73d` supplies the benchmark implementation. The main run starts with
a clean source tree; captured JAR hashes identify every measured dependency.

The matrix compares floating weights loaded into FP32 with the verified Q4_0
GGUF export. Each format has an independent CPU reference: ordinary Torch eager
execution for floating weights, and decoded embeddings plus fixed-block quantized
projections with FP16 inputs for Q4_0. The GGUF bytes match the earlier
[real-model verification](gguf-validation-2026-11-28.md).

## Main comparison

Each path uses identical 32-, 128- and 512-token prompts and eight generated
tokens. Two fresh JVM forks each provide one warm-up and three measured requests
per prompt size: **108 measured requests**, with six samples per cell. Separate
diagnostic workers collect allocation, transfer and native pool observations.
Maximum context capacity is 519; every request decodes seven selected tokens and
leaves the final sampled token uncommitted, following the
[benchmark timing contract](inference-benchmarks.md).

These are medians for the **512-token** prompt:

| Weights / cache / decode | Prefill tokens/s | Decode tokens/s | First token, ms | Observed pool used, MiB |
| --- | ---: | ---: | ---: | ---: |
| FP32 / fixed FP32 | 4,424.15 | 33.36 | 121.82 | 675.32 |
| FP32 / paged FP16 | 8,067.67 | 97.52 | 66.45 | 725.43 |
| FP32 / paged FP16, recorded | 8,047.40 | 89.70 | 66.73 | 725.43 |
| Q4_0 / fixed FP32 | 4,332.08 | 34.94 | 128.65 | 238.21 |
| Q4_0 / paged FP16 | 7,980.33 | 90.52 | 67.33 | 302.95 |
| Q4_0 / paged FP16, recorded | 7,978.44 | 105.93 | 67.39 | 302.95 |

See the [JSON summary](evidence/quantized-benchmark-2026-11-28/summary.json),
[CSV summary](evidence/quantized-benchmark-2026-11-28/summary.csv), raw workers and
reference metadata in the same directory. These local distributions describe one
small model and machine; they are not a universal quantization speedup.

## Storage and execution

Unique resident weights fall from **538,060,032 bytes** to **75,785,472 bytes**,
an 85.9% reduction relative to FP32 execution storage. This compares resident
payloads, rather than the original BF16 checkpoint size. Provider-owned packed
matrices have no FP32 shadow allocation. Native pool observations include these
weights; logical tensor diagnostics exclude their separate native storage.

Paged Q4_0 lowers the observed native pool high-water mark from 725.43 MiB to
302.95 MiB. These are owner-thread observations after correctness checks, with
the limitations described in the benchmark guide. Driver/process totals and
allocator transient peaks are outside this measurement. Paging reserves fewer
KV bytes, while its whole-request pool peak can still exceed the fixed-cache
path. The full 512-position vocabulary output alone consumes 96 MiB.

Every GPU diagnostic request reads exactly **32 bytes of INT32 token IDs**, with
zero FP32 numerical downloads and zero scalar token reuploads. Status readbacks
remain separate. Q4_0 introduces FP16 activation casts: at this prompt size it
adds 1,688 dispatches to the corresponding floating request. Recording reduces
submissions from 3,913 to 560 for either paged format, while preserving the
executed command counts. Capture costs remain in the measured request.

## Numerical acceptance

Every timing and diagnostic worker verifies **1,179,648 vocabulary logits** across
its three cases before accepting measurements, plus exact reference token IDs,
cache growth, reset parity and allocation baselines. All samples must repeat the
expected trajectory for their own weight format.

Floating FP32 keeps `0.003 + 0.0003 * abs(reference)`; paged floating and **all Q4_0
paths**, including fixed FP32 KV, keep the existing
`0.03 + 0.003 * abs(reference)` runtime gate. The maximum observed Q4_0 absolute
error is about 0.03350; acceptance includes the relative term. Workers separately
count stricter FP32-gate violations instead of presenting quantized execution as
FP32-accurate. Input metadata cannot widen either gate.

The 32-token Q4_0 continuation differs from the floating continuation. Both match
their independent references. Runtime agreement does not establish perplexity,
task quality or interchangeability with the floating model; corpus evaluation
retains its own roadmap milestone.

## Longer decoding and the remaining gate

The separate 512-prompt/**40-generated-token** reference uses capacity 551 and
39 decode intervals. Q4_0 with fixed FP32 KV passes all **1,966,080** reference
logits per worker, six timed samples across two forks, and a diagnostic worker.
Median prefill is **4,464.90 tokens/s**, decode **35.19 tokens/s**, and first token
**116.65 ms**. Its [accepted summary](evidence/quantized-benchmark-decode40-fixed-2026-11-28/summary.json)
is separate from the short matrix. All measured JAR hashes match that matrix.

The attempted four-path longer comparison is **rejected**: Q4_0 with paged FP16
exceeds the unchanged logit gate. At zero-based step 9, cache length 521, logit
44812 is `0.2914161682` against reference `0.2593574524`: absolute error
`0.0320587158` exceeds the allowed `0.0307780724`. Recorded paging fails at the
same value. The launcher exits nonzero and emits no accepted combined summary.
The earlier floating workers in that incomplete attempt are not presented as a
complete comparative distribution.

An explicitly untimed [precision probe](evidence/quantized-benchmark-decode40-rejected-2026-11-28/precision-probe.json)
continues through the full reference trajectory. Fixed FP32 KV has zero gate
violations; ordinary and recorded paged FP16 each have **54 of 1,966,080** values
outside the gate, with maximum absolute error about **0.03976**. All 40 greedy
IDs match. Ordinary/recorded output bits match for all 1,966,080 logits, including
two recordings and 39 replay runs across page boundaries. Request allocation
baselines are restored. This narrows the issue to the combined Q4_0/FP16 path;
it does not yet identify the kernel or rounding stage responsible.

The [rejection receipt](evidence/quantized-benchmark-decode40-rejected-2026-11-28/rejection.json),
partial worker logs, reference metadata and standalone probe source are retained
alongside it. These diagnostic outputs are not accepted throughput results.
The long run's dirty-tree flag reflects documentation/evidence additions; the
benchmark implementation and every captured classpath artifact remain unchanged.

Before release, isolate the first diverging attention/normalization/projection
intermediate against the independent reference and the published FP16 contracts,
then rerun the same longer cohort. The acceptance tolerance stays fixed. Versioned
packaging follows this numerical gate.

The [verification record](evidence/quantized-benchmark-verification-2026-11-28.json)
records the passing tests and the separate unresolved model-acceptance failure.

The subsequent [precision investigation](quantized-precision-investigation-2026-11-28.md)
finds that independent CPU FP16 input rounding can also exceed the original
FP32-comparison gate. A portable GPU candidate improves the attention arithmetic
but still misses that model gate and is not deployed. Production selection,
these historical measurements and their acceptance status remain unchanged.
