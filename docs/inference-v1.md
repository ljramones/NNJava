# LLM inference v1 completion plan

The current priority is a bounded release for applications that load and run a
standard Llama decoder. Deliver substantial, verified batches; broader serving and
training features retain their own roadmap milestones.

## Release gates

| Batch | Acceptance | Status |
| --- | --- | --- |
| 1. Frozen quantized weights | Q4_0 GGUF loader, provider-owned matrices, tied readout, prefill/decode/generation, independent logits, lifecycle and packaged consumers | Implemented; see [quantized inference](quantized-inference.md) |
| 2. Application workflow | Consistent public load/tokenize/generate/stream/stop/cancel workflow, explicit model/tokenizer compatibility, executable text example | Implemented in optional `nnjava-inference`; see [text workflow](text-inference.md) |
| 3. Context and memory | Capacity preflight, clear allocation budgets, complete failure/ownership behavior and predictable request cleanup | Implemented scoped payload plans/limits, provider allocation guards and failure cleanup; see [memory contract](inference-memory.md) |
| 4. Reference and performance | Pinned real models, reproducible correctness checks and benchmarks for the selected floating/quantized paths | Controlled floating/Q4_0 matrices implemented; longer Q4_0 + FP16 numerical acceptance remains open; see [measurements](quantized-benchmark-results-2026-11-28.md) |
| 5. Versioned release | Supported architecture/tokenizer/weight matrix, migration notes, clean Maven/JPMS consumers and coherent versioned artifacts | Local `0.1.0-rc1` qualified with fresh Maven/JPMS consumers and pinned models; final numerical acceptance and publication remain; see [qualification](release-candidate-validation-2026-11-28.md) |

## Selected compatibility boundary

The [precision investigation](quantized-precision-investigation-2026-11-28.md)
finds both attention-kernel rounding and deliberate FP16-policy drift. The
original FP32-reference gate remains mandatory; precision-matched diagnostics
cannot replace it. Its release-policy decision remains open.

Java 25, Vectrix 4.1.0 and DynamisGPU 1.14.1 remain the baseline. Support standard
bias-free Llama with full unscaled split-half RoPE, RMSNorm, SwiGLU, MHA/GQA/MQA
and explicitly tied or untied readout. Safetensors F32/F16/BF16 load into FP32.
GGUF v3 supports Q4_0 matrices and mixed F32/F16 matrices/norms. Quantized execution
uses the throughput GPU provider and its published activation/accumulation contract.

Tokenization is explicitly supplied and validated. Existing ByteLevel BPE support
does not establish SentencePiece compatibility or support every embedded GGUF
tokenizer. CPU/exact FP32 inference and throughput FP32/FP16-paged policies retain
their separate numerical gates. Metal is the hardware validation platform so far.

## Following this release

Shared KV pools, prefix sharing/fork/truncate, admission control, continuous
batching, more quantized formats, additional model families/tokenizers, advanced
decoding and broader GPU platforms follow independently. The first CPU
[LM training workflow](lm-training.md) now covers token data/packing, normalized
loss/accumulation and evaluation/resume. [FP32 GPU training](gpu-training.md) now
checks complete Metal updates in both modes and has a recorded scaling baseline.
FP32 SFT/LoRA, activation checkpointing and bounded real-model LoRA qualification
are now implemented. Larger-corpus/full-parameter training follows independently. This inference release does not
require completing that backlog.
