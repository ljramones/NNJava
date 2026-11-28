# Q4_0 GGUF inference verification — 2026-11-28

The first frozen-weight integration passes the existing public model and generation
APIs on Metal, with Vectrix 4.1.0 and DynamisGPU 1.14.1. This is correctness and
ownership acceptance, not a quantized performance or language-quality benchmark.

## Scope and evidence

The [accepted report](evidence/gguf-verification-2026-11-28.json) records model,
reference and resolved numerical/library JAR hashes, reference-tool versions,
hardware and per-policy results. The input is a local Q4_0 export of pinned
`HuggingFaceTB/SmolLM2-135M`, revision
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`: 30 distinct decoder layers,
576 features, GQA, 49,152 vocabulary entries and a tied readout. Assets remain
outside Git; the committed fixtures are small original seeded models.

The reference exporter's source-manifest field was corrected during the text
workflow batch: a tensor-name loop had overwritten that metadata. The
[correction record](evidence/gguf-provenance-correction-2026-11-28.json) confirms
identical before/after GGUF, logits, prompt and generated-ID hashes. Acceptance
was rerun and the report refreshed; numerical gates are unchanged.

The GGUF file occupies 75,802,304 bytes. Only the 35,136 normalization elements
are ordinary FP32 parameters; the 211 unique matrices stay in provider-owned
quantized storage, and embedding/readout share one allocation. This does not
measure total GPU memory, KV storage, scratch or pipeline allocations.

The independent Torch reference implements FP16 activation rounding, sequential
32-code block sums and the published skinny lane tree/tiled block order. It uses
decoded embedding values and Torch FP32 norms/attention. The real prompt is
“The capital of France is”; the full check also includes “Paris.”.

| Execution | All-vocabulary values checked | Maximum absolute logit difference | Gate failures |
| --- | ---: | ---: | ---: |
| Full forward, FP32 attention | 344,064 | 0.023266 | 0 |
| Fixed FP32 KV | 294,912 | 0.021621 | 0 |
| Paged FP16 KV | 294,912 | 0.030438 | 0 |
| Recorded decode with paged FP16 KV | 294,912 | 0.030438 | 0 |

All **1,228,800 values** pass the existing FP16 gate,
`0.03 + 0.003 * abs(reference)`. Each cache path also matches five greedy token
IDs exactly, preserves reset behavior and produces the same IDs through the
generation/streaming adapter. The packaged consumer omits the CPU provider and
training/data modules.

## Precision diagnosis

An FP32 KV cache does not make quantized projection inputs FP32: upstream
`QuantizedGemm` requires FP16 or BF16 activations. Reusing the ordinary floating
model's FP32 gate initially failed. The accepted report retains the stricter
FP32-gate violation counts instead of hiding that difference.

A temporary per-layer trace showed exact first Q/K/V outputs. Their FP32 input
differences were at most `5.96e-8` and rounded to identical half values. After
attention, an `8.20e-8` difference crossed two half rounding boundaries; subsequent
layers accumulated these differences. This explains why a whole quantized model
needs its FP16 execution gate even with FP32 KV. The ordinary FP32 and paged-FP16
benchmark gates are unchanged. Quantization quality against original weights
requires its own corpus/perplexity evaluation.

## Verification completed

- Clean `mvn -Psimd,gpu,metal,benchmarks clean install`: **346 reactor tests**,
  zero failures/errors/skips. The standalone `nnjava-gguf-metal` experiment is
  outside this reactor and is excluded from this count.
- Standalone Maven/JPMS CPU, exact Metal, throughput Metal and Q4_0 consumers pass.
- Two existing Python benchmark-tool tests pass.
- Low-level Metal checks match upstream references bit for bit at widths 64,
  576 and 1,536, with skinny and tiled shapes and non-integral scales; embedding
  lookup is exact. Tiny tied, untied, mixed F16/Q4_0 and floating GGUF models
  cover full/cached/paged/recorded inference and generation.
- Lifecycle checks cover retained and forgotten handles, draining pending work,
  partial import failure, malformed files, unsupported modes/types, shape binding
  preflight and cleanup after a child module throws.

See [the guide](quantized-inference.md) for reproduction commands and supported
file/architecture limits. More quantized formats, larger validation corpora and
controlled quantized benchmarks remain separate acceptance work.
