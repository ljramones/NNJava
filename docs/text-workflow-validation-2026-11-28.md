# Text inference workflow verification — 2026-11-28

The optional `nnjava-inference` module completes the application-workflow batch
of [inference v1](inference-v1.md): local checkpoint/tokenizer loading, structural
compatibility checks, explicit sampling location, text streaming, stops,
cancellation, reuse and deterministic ownership.

## Real-model acceptance

All checks use pinned SmolLM2-135M, Java 25, Vectrix 4.1.0 and DynamisGPU 1.14.1.
The prompt is “The capital of France is”. Safetensors requests generate four
tokens; the separately exported Q4_0 reference generates five. Expected IDs come
from the independent reference files; matching tokenizer hashes are checked
against the original model manifest.

| Source and execution | Cache policies | Evidence |
| --- | --- | --- |
| Safetensors, CPU SIMD with explicit host sampling | Fixed FP32 | [Report](evidence/text-workflow-cpu-2026-11-28.json) |
| Safetensors, exact Metal provider sampling | Fixed FP32 | [Report](evidence/text-workflow-exact-2026-11-28.json) |
| Safetensors, throughput Metal provider sampling | Fixed FP32, paged FP16, recorded paged FP16 | [Report](evidence/text-workflow-throughput-2026-11-28.json) |
| Q4_0 GGUF, throughput Metal provider sampling | Fixed FP32, paged FP16, recorded paged FP16 | [Report](evidence/text-workflow-gguf-2026-11-28.json) |

Every policy passes reference token-ID agreement, streamed-text/result equality,
callback stopping, stop-token inclusion, cross-thread cancellation, cancellation
before a request, reuse after cancellation and request/model tensor cleanup.
The packaged consumers omit training/data modules; GPU acceptance also omits the
CPU provider. Reports include asset, reference and resolved JAR hashes.

Existing numerical acceptance was rerun alongside these workflow checks. Its
FP32/FP16 gates are unchanged. The corrected GGUF source provenance preserves
identical weights and reference values; see [the correction record](evidence/gguf-provenance-correction-2026-11-28.json)
and [quantized verification](gguf-validation-2026-11-28.md).

## Automated checks

- `mvn -Psimd,gpu,metal,benchmarks clean install`: **358 tests**, zero
  failures/errors/skips. The separate GGUF/Metal experiment is excluded.
- Four Python tooling/fixture tests pass without Torch or model downloads. CI
  now checks fixture hashes and provenance, as well as benchmark statistics.
- The standalone Maven/JPMS consumers pass. `nnjava-inference` resolves without
  concrete providers, training or data unless the application adds them.
- Metal adapter tests count **zero FP32 logit downloads** and one scalar token
  read per generated token through the text facade. They also check raw frozen
  weight resources and tensor counts after cancelling/reusing every cache policy.
- Portable tests cover UTF-8 split across tokens, decoder tails after cancellation,
  terminal events, callback exceptions/reentrancy, zero-token requests, BOS/EOS,
  minimum length, vocabulary/control/hash/capacity failures and borrowed ownership.

## Reproduction

Install and compile consumers as described in [the workflow guide](text-inference.md).
With previously verified local model/reference assets:

```sh
python3 tools/verify_module_consumers.py --simd \
  --pretrained-dir /path/to/smollm2 --text-report /tmp/text-cpu.json

python3 tools/verify_module_consumers.py --gpu-metal \
  --pretrained-dir /path/to/smollm2 \
  --pretrained-provider dynamis-gpu-throughput \
  --pretrained-inference paged-fp16 \
  --gguf-dir /path/to/smollm2-q4 --text-report /tmp/text-gguf.json
```

Omit `--gguf-dir` to check safetensors on the selected GPU provider, or select
`--pretrained-provider vectrix-gpu-exact` for its fixed FP32 path. Large model
assets and reference logits remain outside Git. These are correctness/lifecycle
checks, not performance or language-quality measurements.

The next batch addresses the application-facing context/memory contract. Broader
serving, SentencePiece, additional families and arbitrary text-stop matching
remain independent roadmap work.
