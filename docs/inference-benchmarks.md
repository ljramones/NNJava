# Real-model inference benchmarks

`nnjava-benchmarks` supplies an opt-in real-model runner alongside the existing
JMH microbenchmarks. It exercises the public model/session/Ops APIs on pinned
SmolLM2-135M weights, with **Vectrix 4.1.0**, **DynamisGPU 1.14.1** and Java 25.
Models, generated binary references and Python environments stay outside Git.
See the [2026-11-28 measurements](inference-benchmark-results-2026-11-28.md) for
the complete local matrix and the additional 40-token decode comparison.

## Build and prepare the reference

```sh
mvn -Pbenchmarks,gpu,metal verify
mvn -Pgpu,metal -DskipTests install
# The pinned reference environment and checkpoint (tools/pretrained/setup_reference_environment.sh;
# see pretrained-model-validation.md). Later blocks use the same R.
R=${NNJAVA_REFERENCE_HOME:-$HOME/.cache/expresso-bench/nnjava-reference}
"$R/venv/bin/python" tools/pretrained/generate_benchmark_reference.py \
  "$R/smollm2-135m" --output /tmp/nnjava-benchmark-reference
```

The generator verifies asset hashes and pinned Python versions, then uses FP32
CPU eager PyTorch/Transformers to produce complete vocabulary rows at every
generation step. The default prompts contain exactly 32, 128 and 512 tokens,
made by repeating a documented paragraph and truncating its token IDs. Each
trajectory generates eight greedy tokens. Inputs, expected IDs, top-two margins,
provenance and payload hashes are recorded in `benchmark-reference.json`.
Use `--prompt-lengths` and `--new-tokens` for additional explicitly validated cases.
Existing reference files are never overwritten.

Python prepares independent verification data only. Java inference and benchmark
workers have no Python dependency. See [pretrained validation](pretrained-model-validation.md)
for checkpoint acquisition, licensing and reference-environment setup.

## Run the comparison

```sh
python3 tools/benchmark_inference.py \
  --model-dir "$R/smollm2-135m" \
  --reference /tmp/nnjava-benchmark-reference/benchmark-reference.json \
  --output /tmp/nnjava-inference-benchmark
```

Default variants are `cpu-scalar`, `cpu-simd`, `metal-exact`, `metal-throughput`,
`metal-paged` and `metal-replay`. CPU workers select the corresponding Vectrix
classifiers in separate JVMs; GPU workers omit the concrete CPU backend. Use
`--variants cpu-scalar,cpu-simd` for a CPU-only run. Missing artifacts/hardware or
failed verification cause failure rather than a fallback or a partial summary.

The launcher runs hardware workloads sequentially, rotates the starting variant
between forks, and uses two fresh JVM forks, one warm-up request per prompt size,
three measured requests and a common 4 GiB maximum heap by default. Override with
`--forks`, `--warmups`, `--iterations` and `--max-heap`; at least one warm-up and
three samples per fork are required. Choose an empty output directory.
Workers have a 900-second timeout by default; change it with
`--worker-timeout-seconds` for deliberately larger workloads.

Each timing worker loads its own model and uses the same maximum context capacity
for every prompt size. Its first request at each shape is reported separately.
Every trajectory is checked against the independent reference before warmed
samples are accepted: all vocabulary logits, greedy IDs, growing caches, reset
parity and allocation ownership. The unchanged FP32 gate is
`0.003 + 0.0003 * abs(reference)`; paged FP16 uses the separately declared
`0.03 + 0.003 * abs(reference)` gate. Every timed sample must produce the expected IDs.

## Timing definitions

- **Setup:** create the request cache, upload the prompt and synchronize.
- **Prefill:** public session prefill through completed logits, excluding sampling.
- **First token:** request start through the first selected scalar token, including setup.
- **Decode:** first selected token through the final selected token, including
  token feedback, completed model calls and sampling. Eight generated tokens mean
  seven decode steps; the final sampled token is not decoded.
- **Request:** includes setup, generation and cleanup. Allocation baselines must
  be restored afterward.

GPU selection uses provider greedy sampling, one INT32 token read per generated
token and direct sampled-tensor feedback. CPU selection uses Vectrix argmax over
the last logit row. This loop measures public inference APIs; it is distinct from
`GenerationSession`/`DeviceGenerationSession`, which commit the final token before
callbacks. First-token timing here ends at selection, not a generation callback.

Fresh request caches include recording construction in the first decode interval.
The per-cache-length latency series shows that cost separately from later replay
steps. No initialization or first-recording time is silently removed from the
request. Asset verification, context opening and model loading have separate
timings. Hash verification may warm the OS file cache, so loading is not advertised
as cold disk I/O. Only the first shape has fresh model kernels; later first-shape
requests may reuse compiled pipelines.

## Diagnostics and artifacts

Timed workers contain no instrumentation proxies. Separate fresh-JVM diagnostic
workers repeat verified requests and collect:

- logical allocation requests/bytes and operation counts;
- logical host transfers by type, including scalar uploads;
- actual encoded GPU dispatches, submissions, copies, uploads and readbacks;
- recorded command counts multiplied by replay submissions, plus build/run counts;
- observed native pool used/reserved memory and driver usage where available.

Native kernel-error readbacks are reported separately from numerical downloads.
Mapped metadata writes and implicit parameter/staging traffic are excluded from
encoded transfer totals. Logical buffers exclude native scratch. Memory high-water
marks are sampled on the GPU owner thread at allocation, pipeline and submission
boundaries; they include resident weights and may miss internal transient peaks.
They are not guaranteed process-wide driver peaks. Heap observations come from
the instrumented diagnostic pass and must not be used as timed allocation costs.
Native start/final memory snapshots and the logical live-buffer baseline accompany
each high-water mark; pooled memory may already be reserved from validation.

Outputs include per-worker raw JSON/logs, `summary.json` and `summary.csv`.
Summaries preserve sample counts, medians, nearest-rank p95, sample standard
deviation and latency versus cache length. Provenance includes source revision,
dirty-tree status, benchmark JAR/reference hashes, commands, JVM settings, device
and dependency versions. Every classpath artifact is hashed and must stay unchanged
during the run. Host load averages are captured around each worker. These are local measurements for the selected checkpoint,
short decode budget and machine; p95 is descriptive, not a confidence interval.

Shared pools, batching, maximum-context acceptance, Vulkan and
GPU training remain separate work.

## Compare Q4_0 with floating weights

Export a fresh verification GGUF and independent quantized trajectories using the
pinned reference environment. The exporter installs the decoded embeddings and
fixed-block Q4_0 projections in the reference model before generating logits;
it does not compare quantized execution against the original floating weights.
Its scratch buffers are bounded by output-column chunks with identical reduction
order. This Python path prepares evidence only.

```sh
"$R/venv/bin/python" tools/pretrained/generate_gguf_fixture.py \
  --model "$R/smollm2-135m" --output /tmp/nnjava-q4-reference \
  --benchmark-reference
python3 tools/benchmark_inference.py \
  --model-dir "$R/smollm2-135m" \
  --reference /tmp/nnjava-benchmark-reference/benchmark-reference.json \
  --gguf /tmp/nnjava-q4-reference/model.gguf \
  --quantized-reference /tmp/nnjava-q4-reference/benchmark-reference.json \
  --variants metal-throughput,metal-paged,metal-replay,metal-q4,metal-q4-paged,metal-q4-replay \
  --output /tmp/nnjava-q4-comparison
```

Q4_0 variants are opt-in; the default floating matrix is unchanged. The launcher
requires identical pinned source identity, ordered prompt IDs and generation
budgets across references. GGUF bytes are hashed before/after the run and checked
by every worker. Quantized and floating continuations may differ; every sample
must match its own independent expected IDs. Such differences are not a runtime
error or a model-quality assessment.

All Q4_0 policies use the existing `0.03 + 0.003 * abs(reference)` runtime gate,
including fixed FP32 KV, because quantized projections round activations to FP16.
The worker also counts stricter FP32-gate violations. Floating gates stay unchanged;
input metadata cannot widen them. Reports and CSV summaries identify the weight
format, weight hash, reference hash and actual unique resident weight payload.
Native pool observations include packed weights; logical tensor counts exclude
provider-owned quantized storage. Neither is a total VRAM guarantee.

The same two-fork rotation, separate diagnostic JVMs, timing definitions and
minimum sample counts apply to both formats. Use `--prompt-lengths 512
--new-tokens 40` in **both** reference generators to reproduce a separate longer
decode cohort. Do not combine different cohorts into one distribution.

The [2026-11-28 longer Q4_0 result](quantized-benchmark-results-2026-11-28.md#longer-decoding-and-the-remaining-gate)
rejected paged/recorded FP16 under the strict gate. Those workers now apply the
[per-tier gates](q4-fp16-long-tiers-2026-12-08.md): by default the throughput
tier's 0.050 bound; with `-Ddynamisgpu.reproducible=true` and the declared
precision-matched reference, the exact tier's strict gate.

## Reproduce the longer decode case

```sh
"$R/venv/bin/python" tools/pretrained/generate_benchmark_reference.py \
  "$R/smollm2-135m" --output /tmp/nnjava-reference-decode40 \
  --prompt-lengths 512 --new-tokens 40
python3 tools/benchmark_inference.py \
  --model-dir "$R/smollm2-135m" \
  --reference /tmp/nnjava-reference-decode40/benchmark-reference.json \
  --output /tmp/nnjava-benchmark-decode40 --variants metal-paged,metal-replay
```

This separate cohort retains two forks and six samples per path. It tests page
crossings and 39 decode intervals, with context capacity 551. Its results are
reported independently of the eight-token matrix.
