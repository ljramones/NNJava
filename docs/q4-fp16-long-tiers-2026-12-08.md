# Q4-FP16-LONG closed by tier — 2026-12-08

The longer Q4_0/FP16 release gate (`Q4-FP16-LONG`) is **closed**. It is now one
gate per numerical tier, as decided by the project owner:

> Split by tier. The throughput tier accepts FP16 P with the documented bound
> (max 0.0398); the exact tier uses FP32 P. Close the gate on that basis.
>
> Option (a): the exact tier (FP32 P, FP16 KV) is measured against a CPU reference
> that declares FP16 Q/K/V rounding. The throughput tier keeps the original
> FP32-attention CPU reference, with the documented bound 0.0398.

> **Restated 2026-12-09 (owner decision):** the throughput tier's bound is now **0.050**. It is derived from the spread across summation orders (the worst of seven orders, 0.045413, plus 10%), not from the single measured maximum, 0.039762. The tables below record the runs under the bound in force at the time. See [Q4_0 with fixed FP32 KV](q4-fixed-fp32-kv-2026-12-09.md#how-both-documented-bounds-are-derived-owner-decision-2026-12-09).

The workload is unchanged from the [precision investigation](quantized-precision-investigation-2026-11-28.md):
pinned SmolLM2-135M exported to Q4_0, a 512-token prompt, 40 greedy tokens
(1,966,080 compared logits), paged FP16 KV with ordinary and recorded decode.
Production selection and numerics of the default (throughput) path are unchanged.

## How the tiers select attention

| Tier | Selection | Prefill attention kernel | Probabilities P |
| --- | --- | --- | --- |
| Throughput | `dynamis-gpu-throughput`, default DynamisGPU options | `attention.flash.simdgroup` (Metal SIMD-group matrices) | rounded to FP16 (`attn_flash_simdgroup.metal:155` writes `half(pj)`) |
| Exact | `dynamis-gpu-throughput` with `-Ddynamisgpu.reproducible=true` | `attention.flash` (portable flash kernel) | FP32 |

- Q4_0 weights and the paged FP16 cache run only on the throughput provider
  (`GpuBackend.java:161`, `:242`). The `vectrix-gpu-exact` provider is the FP32
  CPU-twin provider and still rejects both; it is not this gate's exact tier.
- The provider creates the fused attention in `GpuPagedAttention.java:41`.
  DynamisMLKernels `AttentionF16` reads DynamisGPU's `KitOptions` when it is
  created (`AttentionF16.java:127`). Without reproducible mode, `matrixPath`
  (`:257`) selects the SIMD-group matrix prefill on Metal for head dimension 64
  (`:568-570`). In reproducible mode it selects the portable kernel (`:572`),
  which keeps FP32 unnormalized probabilities, and fixed-tree decode (`:343`).
- Reproducible mode is DynamisGPU's FIXED tier: every primitive is compiled with
  its fixed-order algorithm (for example `QuantizedGemm` pins TILED). It is an
  existing, supported, process-wide selection; NNJava needs no new switch and the
  default path is untouched.
- A run confirms the selection: the diagnostics worker now counts native
  `attention.*` dispatch labels (results below).

## Gates

Both gates are fixed in `InferenceBenchmark` (`Gate`, `gate(...)`); neither the
reference file nor the command line can widen them.

| Tier | Reference | Acceptance |
| --- | --- | --- |
| Throughput | Original FP32-attention CPU oracle | Greedy IDs equal; maximum absolute logit error ≤ 0.050 (0.0398 until 2026-12-09). Violations of `0.03 + 0.003·abs(ref)` are recorded, not fatal. |
| Exact | Declared precision-matched CPU reference: Q/K/V rounded to FP16, FP32 probabilities | Greedy IDs equal; `0.03 + 0.003·abs(ref)` with zero violations. |

Every other gate is unchanged: floating paths, Q4_0 with fixed FP32 KV, and the
exact tier against the FP32-attention oracle keep the strict relative gates.

`BenchmarkReference` still rejects every `diagnostic_only` reference. It accepts a
precision-matched reference only when it declares `acceptance.tier = "exact"`
with `attention_inputs = "fp16-qkv"` and `probabilities = "fp32"`, **and** the
worker runs the exact tier (reproducible mode), Q4_0 weights and the paged FP16
cache. It can therefore never replace the throughput tier's oracle.
`diagnose_quantized_precision.py --declare-exact-tier` writes that declaration;
without the flag its output stays diagnostic only.

## Results (40-core M4 Max, AC power)

Each row compares all 1,966,080 logits of the teacher-forced trajectory; all
40 greedy IDs match. Ordinary and recorded decode (2 recordings, 39 replay runs)
give identical results within each tier.

| Tier | Policy | Reference | Gate | Max abs error | `0.03 + 0.003·abs(ref)` violations | RMS error | Result |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Throughput | paged FP16 | FP32-attention oracle | max ≤ 0.0398 | 0.039762 | 54 (first: step 9) | 0.008369 | pass |
| Throughput | paged FP16, recorded | FP32-attention oracle | max ≤ 0.0398 | 0.039762 | 54 | 0.008369 | pass |
| Exact | paged FP16 | precision-matched (FP16 Q/K/V) | zero violations | 0.035427 | 0 | 0.007207 | pass |
| Exact | paged FP16, recorded | precision-matched (FP16 Q/K/V) | zero violations | 0.035427 | 0 | 0.007207 | pass |

Native attention dispatches per measured request (30 layers, 39 decode steps):

| Tier | Prefill | Decode |
| --- | --- | --- |
| Throughput | `attention.flash.simdgroup` × 30 (FP16 P) | `attention.decode` and `attention.combine`, 1,170 each (subgroup decode) |
| Exact | `attention.flash` × 30 (FP32 P) | `attention.decode` and `attention.combine`, 1,170 each (fixed-tree decode) |

The throughput result reproduces the 2026-11-28 measurement exactly (54
violations, 0.039762), now on DynamisMLKernels 0.1.0 and DynamisGPU 2.0.0. The
bound leaves only 0.000038 of headroom: any change that moves this trajectory on
the throughput tier must rerun the gate. The exact tier's maximum (0.035427)
differs from the November candidate's 0.034220, which changed attention alone on
DynamisGPU 1.14.1; reproducible mode also fixes the order of every other kernel.

The [gate summary](evidence/q4-fp16-long-tiers-2026-12-08/summary.json) and worker
reports are retained. The commands are below.

### Supporting measurements

An untimed teacher-forced [probe](evidence/q4-fp16-long-tiers-2026-12-08/probe/TierProbe.java)
compares the same trajectory without any acceptance policy; it reproduces the gate
rows exactly. Beyond them it records (all with equal greedy IDs; the "not
adopted" rows needed the experimental build described below):

| Execution | Reference | Violations | Max abs error |
| --- | --- | ---: | ---: |
| Exact tier, paged FP16 / recorded | FP32-attention oracle (FP32 drift, informative) | 24 (step 1) | 0.038406 |
| Throughput tier, paged FP16 / recorded | FP16 Q/K/V reference | 349 (step 28) | 0.044306 |
| Not adopted: `vectrix-gpu-exact` extended to Q4_0/paged (CPU-twin kernels, reproducible attention) | FP16 Q/K/V reference | 643 (step 33) | 0.048328 |
| Not adopted: throughput kernels with reproducible attention only | FP16 Q/K/V reference | 0 | 0.033825 |
| Not adopted: throughput kernels with reproducible attention only | FP32-attention oracle | 2 (step 6) | 0.033654 |

The `vectrix-gpu-exact` extension fails the precision-matched gate, consistent
with the November exact-RMSNorm controls: its CPU-twin normalization changes FP16
activation rounding ahead of the Q4_0 projections. Scoping reproducible mode to
attention alone also passes; it is a narrower alternative that would need a new
NNJava selection API, so the existing reproducible mode defines the exact tier.
The [experimental patch](evidence/q4-fp16-long-tiers-2026-12-08/probe/alternatives-not-adopted.patch)
is retained; it is not in the source tree.

### Observation outside this gate

On the current stack (DynamisMLKernels 0.1.0, DynamisGPU 2.0.0), the default
throughput path with **fixed FP32 KV** has 18 strict-gate violations at step 9
(max 0.042257) against the FP32-attention oracle on this 512+40 workload. On
2026-11-28 (DynamisGPU 1.14.1) it had none (max 0.033494). The benchmark worker
rejects it as well, at step 9, logit 188, error 0.038875
([log](evidence/q4-fp16-long-tiers-2026-12-08/probe/q4-fixed-fp32-kv-worker-rejection.log)).
The manifest's `metal-q4-fixed` entry still records the earlier acceptance; this
needs its own follow-up and does not affect `Q4-FP16-LONG`, which concerns the
paged FP16 cache.

**Resolved 2026-12-09:** the cause is DynamisGPU 1.15.0 moving the m = 1 decode
value product to the SKINNY GEMM, which is the more accurate order per operation.
`metal-q4-fixed` is re-baselined with a documented bound, checked by
`tools/verify_q4_fp16_long.py`. See [q4-fixed-fp32-kv-2026-12-09.md](q4-fixed-fp32-kv-2026-12-09.md).

## Reproduce

The binary fixtures stay outside Git. On the self-hosted runner machine they
live in `/Users/larrymitchell/actions-runner/fixtures/nnjava-q4-long/` with a
`SHA256SUMS` file and a README. CI job `q4-fp16-long` (self-hosted Metal runner, fixtures from the
`NNJAVA_Q4_LONG_FIXTURES` repository variable) runs `tools/verify_q4_fp16_long.py`,
which also checks `metal-q4-fixed` since 2026-12-09.

| File | SHA-256 |
| --- | --- |
| `smollm2-135m/model.safetensors` (and the other pinned files in `tools/pretrained/smollm2-135m.json`) | `80521b40…5da1` |
| `fp32-attention/model.gguf` (exported Q4_0; also `exact-tier/model.gguf`) | `1467d130fb0255723d7e92a74aa0707828e1f22dc22674fcd3c4f8bc6ea49709` |
| `fp32-attention/benchmark-reference.json` (throughput oracle) | `8210230f11f64738925f094f909975af6edaabdfa883f6c62fc8f916422bf621` |
| `fp32-attention/benchmark-logits.f32` | `02316e65ea5ef92f9513f3c8d98914f852194ff752661c00e6ad59d295c5c7f2` |
| `exact-tier/exact-tier-reference.json` (declared exact-tier reference) | `60ed425095668fd1b0ba907550e468317d51e9f7f33102c6e67e7b29c3fcd3f9` |
| `exact-tier/benchmark-logits.f32` | `ebaf8153e1b5d704080cd8c5a3a8a29664608721ec44fd5fb2ca5e8144f3c80a` |

The regenerated FP32 oracle, its logits and the GGUF are byte-identical to the
2026-11-28 originals. The exact-tier logits equal the November `fp16-qkv`
diagnostic payload; only its metadata (the declaration) is new.
`tools/verify_q4_fp16_long.py` pins both reference metadata hashes and the GGUF,
and each reference pins its payload, model files and weights in turn.

To regenerate (CPU only, about one minute per reference; Python 3.12):

```sh
F=/path/to/nnjava-q4-long
python3.12 -m venv /path/to/nnjava-reference
/path/to/nnjava-reference/bin/pip install -r tools/pretrained/reference-requirements.txt
python3 tools/pretrained/fetch_smollm2.py "$F/smollm2-135m"
/path/to/nnjava-reference/bin/python tools/pretrained/generate_gguf_fixture.py \
  --model "$F/smollm2-135m" --output "$F/fp32-attention" \
  --benchmark-reference --prompt-lengths 512 --new-tokens 40
/path/to/nnjava-reference/bin/python tools/pretrained/diagnose_quantized_precision.py \
  --model "$F/smollm2-135m" --reference "$F/fp32-attention/benchmark-reference.json" \
  --attention-inputs fp16-qkv --declare-exact-tier --output "$F/exact-tier"
(cd "$F" && find . -type f ! -name SHA256SUMS ! -name README.txt | sort | xargs shasum -a 256 > SHA256SUMS)
```

`exact-tier-reference.json` embeds the SHA-256 of the declaring tool, so editing
`diagnose_quantized_precision.py` changes its hash (update the pin in
`tools/verify_q4_fp16_long.py`); its logits must stay `ebaf8153…`.

Run both tier gates on Metal (correctness only, a few minutes; under the shared
GPU lock; `DYNAMISGPU_TOOLS` names DynamisGPU's `scripts/` directory, which holds
`benchmark_lock.py`; CI checks it out at `.ci/gpu-build-tools/scripts`):

```sh
mvn -Psimd,gpu,metal,benchmarks -DskipTests install   # or with -Dmaven.repo.local=REPO
DYNAMISGPU_TOOLS=/path/to/DynamisGPU/scripts python3 tools/verify_q4_fp16_long.py \
  --fixtures "$F" --repository ~/.m2/repository --output /path/to/fresh-output
```

The tool runs one fresh diagnostics-phase `InferenceBenchmark` JVM per tier and
policy (no timing), checks each report against its tier's pinned reference, gate
and attention kernel, and writes `summary.json`. It exits nonzero on any failure.
