# Q4_0/FP16 precision investigation — 2026-11-28

> **Update 2026-12-08:** the gate is closed by tier. The throughput tier keeps this
> FP32-attention oracle with a documented 0.0398 bound (restated 2026-12-09 as 0.050, derived from the spread across
> summation orders); the exact tier (DynamisGPU
> reproducible mode, FP32 probabilities) is accepted against a declared
> precision-matched reference. See [Q4-FP16-LONG by tier](q4-fp16-long-tiers-2026-12-08.md).
> The record below is unchanged.

The longer release gate remains **open**. Production GPU selection, reference
payloads and tolerances are unchanged. The production GPU JAR matches the accepted
benchmark artifact byte for byte. A tested portable-attention candidate is retained
as evidence, outside production sources, because it does not satisfy the existing
FP32-reference requirement.

## What the comparisons establish

All model comparisons use the pinned 512-token SmolLM2 Q4_0 prompt, 40 generated
tokens and 1,966,080 vocabulary logits. Every listed trajectory has identical
greedy IDs. The fixed gate remains `0.03 + 0.003 * abs(reference)`.

| Execution | Reference | Violations | Maximum absolute error |
| --- | --- | ---: | ---: |
| Production GPU, FP32 KV | Original FP32-attention CPU | 0 | 0.033494 |
| Production GPU, FP16 paged/recorded | Original FP32-attention CPU | 54 | 0.039762 |
| Portable-attention candidate, FP16 paged/recorded | Original FP32-attention CPU | 2 | 0.034895 |
| Independent CPU, rounded FP16 Q/K/V | Original FP32-attention CPU | 7 | 0.036038 |
| Independent CPU, FP32 Q and rounded FP16 K/V | Original FP32-attention CPU | 1 | 0.033278 |
| Production GPU, FP16 paged/recorded | CPU with rounded FP16 Q/K/V | 349 | 0.044306 |
| Portable-attention candidate, FP16 paged/recorded | CPU with rounded FP16 Q/K/V | 0 | 0.034220 |

Absolute maxima alone do not determine acceptance; the relative term also applies.
The CPU controls show that deliberate input/cache rounding can itself exceed this
particular cross-precision model gate. That does not waive the gate or prove that
every GPU error is expected. It distinguishes runtime agreement with the chosen
precision policy from drift relative to a different, FP32-attention computation.

## First-layer arithmetic

The two GPU attention kernels receive bit-identical first-layer Q/K/V inputs.
A separate FP64 attention calculation rounds those inputs to FP16, then evaluates
causal attention without further half rounding. Across 294,912 output values:

| Kernel | Maximum error versus rounded-input FP64 reference | RMS error |
| --- | ---: | ---: |
| Metal matrix prefill | 0.000062999 | 0.0000009944 |
| Portable prefill | 0.0000002824 | 0.00000000648 |

The published Metal `attn_flash_simdgroup.metal` writes `half(pj)` for each
unnormalized softmax probability before the matrix value product. Selecting FP32
output does not remove that intermediate rounding. The portable path retains
FP32 probabilities. Q/K/V rounding itself contributes up to about 0.00022249 at
this layer relative to unrounded input attention; both effects can propagate
through subsequent quantized projections.

The candidate disables the optional matrix feature only for the attention
primitive through a non-owning device view. It preserves FP16 Q/K/V conversion,
the paged cache, native decode, recording and all other provider capabilities.
No NNJava shaders, CPU fallback or dependency upgrades are involved.

Its targeted hardware regression compares with FP64 calculations over declared
half inputs at widths 64 and 128. The old matrix selection fails at width 64 with
maximum error `0.000111058`; the candidate passes its `0.000002` check. All 374
candidate Java tests pass. Nevertheless, the original model gate still fails at
step 1, inside the previously accepted short trajectory. The candidate is **not
deployed**. Exact-RMSNorm controls also worsen model agreement and are not adopted.

## Reproduce the CPU controls

Use the pinned reference environment and original longer benchmark assets:

```sh
/tmp/nnjava-reference/bin/python tools/pretrained/diagnose_quantized_precision.py \
  --model /tmp/nnjava-smollm2-validation \
  --reference /tmp/nnjava-q4-reference-decode40/benchmark-reference.json \
  --attention-inputs fp16-qkv --output /tmp/nnjava-precision-qkv
# Repeat in a fresh output directory with --attention-inputs fp32-q-fp16-kv.
```

The tool verifies source assets and versions, independently executes the declared
rounding boundaries, preserves the Q4_0 export bytes, and writes
`precision-reference.json` and `precision-drift.json`. Diagnostics compare only
shared token histories, excluding rows after generated trajectories diverge.
All numerical binaries remain outside Git. Python is verification tooling only.

Diagnostic references carry `diagnostic_only` and explicit attention-input
metadata. `BenchmarkReference` rejects them before GPU opening. A real diagnostic
reference was rejected with a nonzero launcher exit and no accepted summary.
They cannot silently replace the existing release oracle.

## Release decision and upstream work

Two different requirements are possible: retain FP32-reference agreement as a
mandatory cross-precision quality gate, or accept runtime correctness against an
independent precision-matched reference while separately measuring FP32 drift.
The current roadmap explicitly chooses the former; changing it requires a
decision. No such change is assumed. Fixed FP32 KV remains the accepted longer
Q4_0 path.

The [upstream request](dynamisgpu-attention-precision-request.md) proposes explicit
attention precision selection and complete intermediate-precision contracts.
Selecting portable attention alone does not close the current model gate.

Raw comparisons, candidate sources, input hashes and verification are in the
[evidence directory](evidence/quantized-precision-investigation-2026-11-28/).
The final production tree passes **372 Java tests**, six portable Python tests
and three pinned-reference Python tests. Experimental sources are excluded from
the production build.
