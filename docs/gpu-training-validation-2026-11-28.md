# GPU training validation and scaling baseline — 2026-11-28

NNJava now executes complete FP32 causal-transformer training steps on native
Metal in both numerical modes. Exact mode matches CPU bits; throughput passes
the fixture's unchanged numerical gate. Larger of the two measured fixtures
benefits from GPU execution; the smaller one remains faster on CPU.

Source: `e0d32d74db0cae0aeab81e158294825a71e4baa2`, clean before both runs.
Environment: JDK 25.0.4, Apple M4 Max, Vectrix 4.1.0 and DynamisGPU 1.14.1.
The [implementation guide](gpu-training.md) defines scope and reproduction;
[validation JSON](evidence/gpu-training-2026-11-28/validation.json) records commands
and acceptance. Raw [small](evidence/gpu-training-2026-11-28/small/summary.json)
and [wide](evidence/gpu-training-2026-11-28/wide/summary.json) reports include artifact
hashes, JVM commands, load observations and every timing/diagnostic sample.

## Correctness and consumer acceptance

- 399 Java tests pass with scalar CPU/native Metal, and with SIMD CPU/native
  Metal; no failures, errors or skips. The final loss-contract/benchmark checks
  also pass independently. Nineteen portable Python tooling tests pass.
- Cross-entropy tests cover NONE/SUM/MEAN, ignored/all-ignored/empty rows,
  noncontiguous inputs, arbitrary upstream gradients, ignored NaN seeds, invalid
  labels and unsupported widths. Device errors propagate through completion.
- SGD/momentum/Nesterov and AdamW match their independent upstream references,
  including offsets, strided gradients, moments and large step counters. Public
  optimizers reject nonfinite gradients before updating. Six injected scratch
  failures across both modes leave no GPU buffer-handle leaks.
- Three complete packed-transformer updates check loss, every gradient and every
  parameter against CPU. GPU checkpoint resume reproduces model/optimizer slots,
  loop metrics, shuffled loader/dropout state and final archive bytes.
- Standalone Maven/JPMS consumers pass. The new GPU Trainer consumer has **no CPU
  backend module**, runs 16 AdamW updates in each mode, reduces fixture perplexity
  from 11.580 to 4.909 and verifies byte-identical resume. Existing inference and
  optional-dependency isolation checks continue to pass.

Each timing worker builds a CPU reference outside timing, verifies three initial
updates, then compares final weights, gradients, moments, counters and dropout
state after warm-up/sampling. Every step loss is checked. The small fixture checks
165,131 values per worker; the wider fixture checks 2,888,715. Exact mode has zero
bit differences. Maximum throughput absolute error is `4.76837158203125e-7` on the
small cohort and `9.5367431640625e-7` on the wide cohort, within the preselected
`3e-4 * max(1, abs(reference))` gate. This fixture gate is not a model-wide bound
for arbitrary architectures, lengths or training durations.

## Workload and measurement policy

Both fixtures use two decoder blocks, GQA (4 query/2 KV heads), split-half RoPE,
SwiGLU, tied embeddings/readout and dropout 0.05. Packed documents have causal
boundary masks/reset positions and one padded prediction position. Microbatch
size is 2 and accumulation is 2. AdamW uses rate `.001`, epsilon `1e-4`, decay
`.01`, warmup/cosine scheduling and global clipping 1. The library's default
epsilon remains `1e-8`.

| Cohort | Width / hidden / vocabulary / context | Unique parameters | Valid tokens per update |
| --- | --- | ---: | ---: |
| Small | 32 / 64 / 64 / 16 | 20,640 | 63 |
| Wide | 128 / 256 / 512 / 64 | 361,088 | 255 |

Each variant uses two fresh JVM forks, three warm-up updates and five measured
updates per fork: ten samples. Execution order rotates between forks. Separate
diagnostic JVMs observe one update after matching verification/warm-up; their
proxies do not run in timed workers. Models continue updating during sampling.

Wall time includes data/mask construction, uploads, forward/backward, gradient
accumulation/normalization, clipping, metrics/readbacks, AdamW and synchronization.
CPU oracle construction, initial supplied-weight loading, verification snapshots
and persistence are excluded. Inputs/kernels can already be cached. These are
small deterministic workload measurements, not real-model pretraining results.

## Measured medians

| Cohort | Scalar CPU ms/step | SIMD CPU ms/step | Metal exact ms/step | Metal throughput ms/step |
| --- | ---: | ---: | ---: | ---: |
| Small | 7.373 | 6.625 | 28.180 | 30.618 |
| Wide | 139.504 | 71.057 | 33.182 | 37.186 |

| Cohort | Scalar CPU valid tokens/s | SIMD CPU valid tokens/s | Metal exact valid tokens/s | Metal throughput valid tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Small | 8,544 | 9,510 | 2,236 | 2,058 |
| Wide | 1,828 | 3,589 | 7,685 | 6,858 |

For the wide fixture, median latency favors exact Metal by about 2.14× over SIMD
CPU and 4.20× over scalar CPU; throughput Metal is about 1.91× and 3.75× faster.
Exact/throughput are numerical selections, not a universal speed ranking.
The small fixture has too little arithmetic to amortize this GPU orchestration.
Two forks establish a local baseline, not a cross-machine confidence claim.

## Allocation and transfer diagnostics

Each measured GPU update makes 774 queue submissions and 72 downloads under the
current host-orchestrated Trainer. Small/wide exact updates issue 1,300/1,492
dispatches; throughput issues 1,370 at both sizes. Each update performs 20 unique
parameter updates. Throughput requests 1,688 native buffer allocations per update;
exact requests 1,124. These include temporary handles, not necessarily new driver
allocations. This is evidence for future submission/scratch/finite-check batching,
not a claim that changing one counter alone predicts an end-to-end speedup.

Wide logical parameters, gradients and moments start at 5,777,408 bytes, including
2,888,704 bytes of optimizer state. Observed logical peaks are 12,293,716 bytes
exact and 12,555,344 throughput. Native observed used-byte peaks are 13,032,704
and 12,634,624 respectively, with 134,217,728 bytes reserved by native pools.
Allocation counts/used bytes return to the matching warmed baseline after the
diagnostic step. These are owner-thread observations, not driver-wide peak memory.
Host heap observations also include the untimed CPU oracle and JVM overhead.

## Reproduce and remaining limits

```sh
python3 tools/benchmark_training.py --output target/training-small
python3 tools/benchmark_training.py --output target/training-wide \
  --width 128 --vocabulary 512 --sequence 64
```

Build/install and native setup are in the implementation guide. Preserve raw
reports before `mvn clean`, and use fresh output directories. Production pins
remain unchanged. CPU initialization is explicit outside measured execution;
GPU default normal initialization, convolution/pooling, mixed precision,
activation recomputation and SFT/LoRA remain unsupported/unqualified here.
Vulkan and real-model/large-corpus training require their own acceptance runs.
The longer Q4_0/FP16 inference gate remains open; no inference selector or
tolerance was changed to obtain these training results.
