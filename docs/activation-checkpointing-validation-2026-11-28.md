# Activation checkpointing validation and memory tradeoff

FP32 activation checkpointing is verified on scalar/SIMD Vectrix CPU and exact/
throughput Metal, including full-model and LoRA training. The complete suites each
pass **441 Java tests**; 20 portable Python tests and independent Maven/JPMS
consumers also pass. The GPU consumer runs checkpointed SFT/LoRA without the CPU
numerical backend in its module graph.

Implementation: `c2b45dab66cb12433edb4815aed36c23c4aa89d8`, with separately audited
formatting preserved in `0ef0770`. The stack remains JDK 25.0.4, Vectrix 4.1.0 and
DynamisGPU 1.14.1 on an Apple M4 Max. See the [API guide](activation-checkpointing.md)
and [machine-readable validation](evidence/activation-checkpointing-2026-11-28/validation.json).

## Correctness and persistence

Fifteen new CPU tests cover an independent VJP calculation, repeated aliases,
strided boundaries, BOOL masks, identity/constant regions, nested recomputation,
undeclared parameter rejection, failure cleanup and preservation of prior leaf
gradients. Module tests replay all declared dropout state, including repeated use
of one module. Decoder segment sizes one, two and beyond the block count preserve
the fixture's ordinary logits/gradients. Frozen embedding outputs can still enter
LoRA regions whose parameters require gradients.

Four native tests check full/LoRA training against CPU and byte-identical resume
in both GPU modes, with packed positions/masks, token-weighted accumulation,
clipping and dropout. Ordinary and checkpointed CPU/Metal exact measurements have
zero maximum reference error. The throughput measurements stay within the
unchanged `3e-4 * max(1,abs(reference))` gate; maximum observed error is
`1.0710209608078003e-6`.

Trainer v4 records training execution configuration separately from architecture
and model-only weights. Wrong policies fail before restore mutation. Tests retain
v1/v2/v3 metadata migration under the documented default-execution restrictions.
The runnable `activation-checkpointing` example verifies response-only LoRA,
unchanged base weights, adapter reload/merge/unmerge and exact full resume.

## Matched eight-block measurements

Both policies use width 32, vocabulary 64, eight decoder blocks, sequence length
32, batch size one and accumulation two: **63 valid tokens per update**. The model
uses GQA, RoPE, SwiGLU, tied readout and embedding dropout. The two-block policy
recomputes four segments. The oracle always uses ordinary CPU execution.

Each variant has two fresh timing JVMs, three warmups and five measured steps per
JVM. Memory/transfer instrumentation runs in a separate untimed JVM per variant
and policy. Timing includes the complete synchronized Trainer update, including
batch construction/uploads, loss/metrics, backward, clipping and AdamW. Both runs
have clean source identity and identical artifact, initial-weight and corpus
hashes. Raw commands, logs, samples and diagnostic reports are retained under
[ordinary](evidence/activation-checkpointing-2026-11-28/ordinary/summary.json) and
[recomputed](evidence/activation-checkpointing-2026-11-28/recomputed-2/summary.json).

| Path | Ordinary tensor peak, MiB | Recomputed tensor peak, MiB | Peak reduction | Median step, ordinary → recomputed | Time cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU scalar | 2.703 | 1.838 | 32.0% | 25.19 → 33.93 ms | 34.7% |
| CPU SIMD | 2.703 | 1.838 | 32.0% | 20.11 → 26.43 ms | 31.4% |
| Metal exact | 2.719 | 1.869 | 31.3% | 79.43 → 90.22 ms | 13.6% |
| Metal throughput | 2.719 | 1.853 | 31.8% | 85.19 → 96.60 ms | 13.4% |

These peaks include persistent tensor storage and temporary tensors. They are
observed **logical tensor payload**, excluding Java object overhead, provider
padding and backend scratch. Matrix operations increase from 438 to 582 per
update; cumulative allocations and command counts also rise. Lower simultaneous
storage does not imply fewer allocations or faster execution.

The observed native `usedBytes` high-water mark also drops: exact Metal
2,966,528 → 2,068,992 bytes and throughput 2,967,808 → 2,037,504 bytes. The reserved
Metal pool stays **128 MiB**, and reported device usage stays unchanged. These
owner-thread observations do not establish a driver-wide peak or reduced process
memory. Local backward currently synchronizes before returning contributions;
submission/finite-check batching remains independent optimization work.

## Remaining boundaries

This establishes a measured tradeoff for one small fixture, not large-model
training throughput, adaptation quality or memory capacity. Larger models,
Vulkan, offloading, mixed precision, QLoRA and selective operator policies require
their own qualification. Custom regions must declare all modules/dependencies,
replay mutable state through the module contract and avoid external side effects.

The existing unpublished RC1 ZIP remains byte-identical with SHA-256
`b6ff7f92a29cc9b95d1ead9b0e3e91011dd1142588cf539655cc7b2aac8e3df5`.
No release was published, dependency versions changed or longer Q4_0/FP16
inference tolerances relaxed; that separate numerical gate remains open.
