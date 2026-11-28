# SmolLM2 inference measurements — 2026-11-28

The comparison uses **SmolLM2-135M**, 30 distinct decoder layers, tied readout,
538,060,032 bytes of unique FP32 parameters, an Apple M4 Max, Java 25.0.4,
**Vectrix 4.1.0** and **DynamisGPU 1.14.1**. All modes load the same pinned BF16
source weights into FP32 storage. Paged modes round Q/K/V and cache storage to
FP16 explicitly. Source `d16dd27` supplies the measured binaries.

Two fresh JVM forks each run one warm-up and three measured requests per case.
Every variant passes independent all-vocabulary reference checks, exact generated
IDs, reset parity and allocation ownership. The main matrix has 108 measured
requests: six variants, three prompt lengths and six samples per cell. Context
capacity is 519 for every main-matrix case. GPU workers omit the CPU backend.

## Main results

These are median wall-clock rates for a **512-token prompt and eight generated
tokens**, including seven decode steps. First-token latency includes cache/prompt
setup, completed prefill and selection. Request caches are fresh; recording
construction is included. CPU plain uses the published non-incubator classifier;
the JVM may still apply its own optimizations.

| Path | Prefill tokens/s | Decode tokens/s | First token, ms |
| --- | ---: | ---: | ---: |
| CPU plain | 19.70 | 2.38 | 25,993.89 |
| CPU SIMD | 95.83 | 2.62 | 5,343.43 |
| Metal exact FP32 | 1,677.94 | 21.98 | 306.79 |
| Metal throughput FP32 | 4,384.67 | 33.05 | 123.54 |
| Metal paged FP16 | 8,072.70 | 97.43 | 66.37 |
| Metal paged FP16 + replay | 8,031.47 | 89.86 | 67.03 |

The [JSON summary](evidence/inference-benchmark-2026-11-28/summary.json) and
[CSV summary](evidence/inference-benchmark-2026-11-28/summary.csv) include the
32- and 128-token cases, distributions, per-cache-length latency and diagnostics.
Raw worker reports and commands are retained alongside them. These are local
results for this checkpoint and fixed workload; they establish a reproducible
baseline rather than a hardware-wide throughput guarantee.

## Broadcast packing fix

The initial run exposed scalar mask expansion into one four-byte copy per output
element. With nine query heads, 512 tokens and 30 layers, that broadcast alone
could encode **70,778,880 copies per prefill**. The adapter now uses the published
integer identity `Cast` primitive to pack 32-bit views through rank four in one
dispatch per tensor. It preserves FP32 payloads and integer/Boolean words.

The completed initial exact-mode worker measured about **9.14 tokens/s** for
512-token prefill; the fixed matrix measures **1,677.94 tokens/s**, approximately
184 times faster for that case. The initial observations have one fork and three
samples; the fixed matrix has two forks and six samples. See the labelled
[initial reports](evidence/inference-benchmark-2026-11-28/before-copy-fix/README.md).
The model and acceptance gates are the same. Regression tests check both numerical
bits and bounded command counts.

## Replay and longer decoding

Replay reduces submissions for the 512-token/eight-token request from **3,913 to
560**, while both paged paths execute **5,210 dispatches**. Its first capture and
subsequent page rebuilds have visible latency costs. Fewer submissions did not
improve the measured Metal decode rate in these tests.

An additional independently verified **40-token** continuation uses capacity 551,
39 decode steps and two recordings across page boundaries. Six samples per path
give **98.55 tokens/s** for ordinary paged decoding and **93.63 tokens/s** for
replay. The replay interval at cache length 545 has median latency **15.83 ms**,
compared with **10.25 ms** for ordinary paging. See the
[longer-decode summary](evidence/inference-benchmark-decode40-2026-11-28/summary.json).
The benchmark JAR and shared dependency hashes match the main matrix; its dirty
tree flag reflects documentation/evidence additions during collection.

## Memory and transfers

Separate untimed diagnostic requests observe the following whole-request native
pool used-byte high-water marks, including resident weights:

| 512-token path | Observed pool used, MiB |
| --- | ---: |
| Exact FP32 | 683.36 |
| Throughput FP32 | 675.32 |
| Paged FP16, ordinary or recorded | 725.43 |

FP16 reduces the KV payload, while this workload's observed whole-request peak is
higher. Live activations, asynchronous lifetimes and allocator behavior also
matter. Every path currently projects all prompt positions to vocabulary logits;
that output alone occupies **96 MiB** at 512 tokens. These owner-thread pool
observations follow the [measurement definitions](inference-benchmarks.md), with
start/final snapshots; they do not measure a process-wide driver peak.

All GPU diagnostic requests download exactly one INT32 token per generated token,
with zero FP32 numerical downloads and zero scalar INT32 reuploads. Native status
readbacks, encoded copies/uploads and their measurement exclusions are reported
separately.

## Next optimization targets

- CPU decode remains sensitive to cache length despite strong SIMD prefill gains.
  General GQA gather currently allocates coordinate arrays per copied element;
  profile that path and consider direct grouped attention or block copies.
- GPU FP32 masking still materializes broadcasts and expanded heads. Native
  strided selection and grouped attention are candidates for reducing temporary work.
- A last-token-only prefill readout could avoid unused vocabulary projections
  and their large output allocation.
- Quantify recording parameter-patch/rebuild and synchronization costs before
  selecting replay as a default optimization.

Operation counts and source inspection nominate these targets. Focused CPU/GPU
profiles should quantify their costs before changing algorithms. Quantized model
placement, batching, maximum-context validation, Vulkan and GPU training retain
their separate roadmap gates.

The [verification record](evidence/inference-benchmark-verification-2026-11-28.json)
records 335 passing Java tests, two Python checks, source revisions, complete
request counts, artifact consistency and the remaining limits.
