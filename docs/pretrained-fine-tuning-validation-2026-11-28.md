# Pretrained LoRA validation — 2026-11-28

The full SmolLM2-135M LoRA workflow passes on scalar CPU, SIMD CPU and both Metal
modes, with activation checkpointing disabled and enabled. Exact Metal takes a
median **308 ms per optimizer update**, versus **1,695 ms** on SIMD CPU and
**5,848 ms** on scalar CPU for this recipe. Two-block recomputation lowers total
observed peak live tensor payload by about **11%**, at a **17–20%** Metal time cost.

These are bounded adaptation measurements on a tiny response-only fixture.
They establish pipeline correctness and identify optimization targets; they do
not establish general adaptation quality or large-corpus training performance.

## Model, data and execution

- Java 25.0.4, Apple M4 Max, Vectrix 4.1.0 and DynamisGPU 1.14.1.
- Pinned `HuggingFaceTB/SmolLM2-135M`, revision
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`; all four asset hashes are verified.
- All 30 decoder blocks, width 576, GQA, RoPE, tied embedding/readout and the
  full 49,152-token vocabulary. BF16 checkpoint storage expands to FP32.
- **134,515,008 frozen base values** and **230,400 trainable adapter values**:
  rank 4, alpha 8, dropout .05, seed 42, query/value targets in every block.
- AdamW rate .003, epsilon `1e-4`, decay .01, global norm limit 1; eight updates,
  batch size 1, accumulation 2, sequence length 32, deterministic shuffle 123.
- Original [eight-training/four-validation-example fixture](../tools/pretrained/finetuning-fixture.json).
  Explicit BOS/EOS and response-only loss produce four supervised targets per
  update, while processing 64 padded input slots. Training input padding is 56.6%.

The separate [public API consumer](../examples/finetuning-consumer) loads real
weights and tokenizer assets, creates data and LoRA through public builders,
and trains through `Trainer`. GPU JVM module paths omit the CPU backend and
reject its presence. CPU preparation initializes portable A/B factors; no CPU
numerical fallback or GPU random initializer is used in GPU workers.

## Correctness and independent verification

All eight provider/policy cases pass frozen-base identity and absent-gradient
checks, first/final adapter weight/gradient/optimizer comparisons, full mid-run
checkpoint resume, adapter reload, CPU-adapter portability and merge/unmerge.
Scalar CPU, SIMD CPU and exact Metal are bit-identical, including final archive
hashes for each execution policy. Every restored run reproduces its own final
checkpoint byte for byte. Throughput checks compare 1,843,202 FP32 values per
case across the first/final snapshots; maximum absolute error is `6.41e-5`, maximum
gradient relative L2 is `.001085`, and minimum gradient cosine is `.99999948`.
All original bounds remain unchanged.

An independent pinned FP32 eager PyTorch reference loads the base and trained
factors after eight Java updates. It checks all **1,572,864 logits** and
**230,400 unclipped adapter-gradient values** with dropout disabled:

| Comparison | Observed maximum | Acceptance bound |
|---|---:|---|
| Logit absolute error | .00040245 | `.003 + .0003 * abs(reference)` |
| Gradient absolute error | .00021128 | `3e-4 * max(1, abs(reference))` |
| Gradient relative L2 | .00151302 | <= .01 |
| Gradient cosine, minimum | .99999888 | >= .9999 |

Cross-entropy differs by `.00006419`. PyTorch is a verification tool; Java
applications and published library modules have no PyTorch dependency.

Dropout-disabled, token-weighted fixture evaluation changes as follows:

| Split | Supervised tokens | Cross-entropy before → after | Perplexity before → after |
|---|---:|---:|---:|
| Training | 16 | 7.64036 → .51964 | 2,080.50 → 1.68143 |
| Validation | 8 | 7.22073 → .51386 | 1,367.49 → 1.67174 |

Final response/EOS token accuracy is 87.5% on both splits. Distinct prompts/IDs
avoid split duplication, but the tiny shared yes/no format limits interpretation.
These numbers are not a benchmark of Java reasoning or general language ability.

## Controlled timing and memory

Each provider/policy has two fresh timing JVMs, three warmup updates per JVM and
five measured updates per JVM: **10 samples per row/policy**. Training includes
batch construction/uploads, forward/backward, accumulation, clipping, metrics,
AdamW and completion. Loading, checkpoint IO, evaluation and reference snapshots
remain outside timing. A separate untimed JVM supplies each memory/count report.

| Provider | Ordinary update, ms | Checkpointed update, ms | Ordinary tensor peak, MiB | Checkpointed tensor peak, MiB |
|---|---:|---:|---:|---:|
| CPU scalar | 5,847.7 | 7,977.6 | 595.7 | 530.0 |
| CPU SIMD | 1,694.8 | 2,140.1 | 595.7 | 530.0 |
| Metal exact | 308.2 | 360.7 | 599.9 | 533.2 |
| Metal throughput | 381.1 | 458.6 | 598.5 | 533.2 |

Exact Metal is 19.0× faster than scalar CPU and 5.5× faster than SIMD CPU here.
Exact/throughput describe accuracy contracts; neither name guarantees a speed
ranking for every workload. Rates distinguish four supervised targets from 64
padded input slots per update and are unrelated to inference decode tokens/s.

The warm live-tensor baseline is 541,746,432 bytes. Recomputation cuts total
observed live payload by 10.9–11.1%; the additional peak above that baseline falls
by 79.8–83.1%. The additional peak is not a pure activation-memory measurement.
Payload excludes Java objects, provider padding and backend scratch.

Observed native Metal used-byte high water falls from 628.7 to 560.6 MiB in exact
mode and 622.5 to 554.3 MiB in throughput mode. Reserved pool high water falls
from 748 to 684 MiB and 748 to 620 MiB respectively. Native samples occur at public
backend boundaries, can miss internal transients and do not establish a
driver-wide peak. Two forks do not establish confidence intervals or performance
across other machines, models or sequence lengths.

## Findings and next work

Every update performs **372 logical host downloads totaling only 1,264 bytes**.
`Gradients.clipGlobalNorm` checks 120 gradients for finiteness and reads 120 norms;
`BaseOptimizer.step` checks the same 120 gradients again before any update.
Those 360 individual reads make batched validation/norm readback the next
bounded PERF-01 task. Counts identify candidates, not their isolated time cost.

Ordinary execution requests 8,096 logical tensor allocations and 1,912 matrix
multiplications per update; checkpointing raises these to 10,406 and 2,692.
Allocation/submission reuse and measuring existing document packing follow the
readback work. The [prioritized implementation plan](training-optimization-next.md)
defines correctness, measurement and ownership requirements for those changes.

Full training checkpoints are 541,025,468 bytes; save takes roughly 1.1–1.5 seconds
and restore 1.4–1.9 seconds. Buffered IO preserves version-1 archive bytes and CRC.
A legacy fixture crossing the 64-KiB boundary covers compatibility, corruption
and truncation. Adapter-only save still spends about 1.1–1.3 seconds computing
the full base fingerprint; checkpoint/fingerprint work is outside update timing.

## Verification, provenance and reproduction

- Scalar/Metal reactor install: **442 tests**, no failures, errors or skips.
- SIMD/Metal reactor tests: **442 tests**, no failures, errors or skips.
- Portable Python checks: **29 tests**, all passing.
- External Maven examples and isolated JPMS consumers, including native Metal
  training/inference and the new fine-tuning self-test, pass.
- Eight real-model qualification cases, 16 timing workers, eight diagnostic
  workers and the independent PyTorch comparison pass.

Java qualification ran from clean source `45abdb8ee5380fb60cab8f60fae2cab592932b2a`.
The reference launcher initially dereferenced a virtual-environment interpreter
symlink and selected Python without its dependencies. The corrected driver at
clean source `091ccb152376dea79a982d4e2ea33bb822af7da5` reuses the accepted Java
reports only after matching Java artifact/class, manifest, recipe, data and
payload hashes. It retains the original command/source provenance separately;
independent reference and all measurements ran under the corrected driver.

The [reproduction guide](pretrained-fine-tuning.md) gives fresh-run commands.
Committed evidence includes [validation](evidence/pretrained-fine-tuning-2026-11-28/validation.json),
[raw summary](evidence/pretrained-fine-tuning-2026-11-28/summary.json),
[independent reference](evidence/pretrained-fine-tuning-2026-11-28/independent-pytorch.json),
per-worker reports, commands and logs. Model weights, adapters, full checkpoints
and FP32 reference payloads remain outside Git; reports retain their identities.

Full-parameter real-model training, larger corpora, long-context training, QLoRA,
mixed precision, Vulkan and distributed training retain separate qualification.
The existing longer Q4_0/FP16 inference gate remains open, with its bounds and
production kernels unchanged. The preserved RC1 bundle is neither regenerated
nor published by this work.
