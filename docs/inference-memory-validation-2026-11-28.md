# Context and storage-budget verification — 2026-11-28

The third [inference v1](inference-v1.md) batch adds explicit plans and scoped
payload budgets. It does not claim a total heap/VRAM limit or a peak-memory
estimate; [the contract](inference-memory.md) defines each boundary.

## Verified behavior

- Clean CPU SIMD/Metal/benchmark-module installation passes **369 Java tests**
  with zero failures/errors/skips; four Python tooling/fixture tests also pass.
  The standalone GGUF/Metal experiment is excluded from the reactor count.
- Import plans survive source-mapping closure and match actual unique storage
  for tied/untied models. Malformed mappings and insufficient weight/import
  budgets reject before any backend tensor allocation.
- Model policies cannot be weakened by child sessions. Prompt, generation,
  context, logits and full-cache budgets are checked before opening a cursor.
  A zero-generation request allocates neither cache nor logits.
- FP16 paged plans round to physical page capacity. For the tiny original
  checkpoint at context 33, fixed FP32 K/V costs 8,448 bytes; FP16 reserves
  64 tokens and costs 8,192 bytes. A limit one byte smaller rejects before pool
  creation; the exact boundary succeeds in ordinary and recorded sessions.
- GPU BOOL word width and FP16/BF16 padding are included. Packed Q4_0 weights
  can exceed the individual tensor cap because their separate weight/import
  budgets govern them; no FP32 shadow allocation is introduced.
- A large intermediate allocation is refused on CPU and Metal even when the
  admitted weight/cache/output subtotal fits. The failed request closes its
  buffers/cache; a shorter request then succeeds on the healthy context.
- Frozen inter-layer aliases and a tied floating readout count once. A provider
  that cannot enforce a finite tensor policy fails explicitly and is closed.
- Checked arithmetic rejects overflowing plans. Generic autoregressive adapters
  support token caps but reject finite storage policies whose geometry is unknown.

## Real-model checks

Pinned SmolLM2-135M, Vectrix 4.1.0 and DynamisGPU 1.14.1 are used. The packaged
consumer pins source/tokenizer hashes, compares planned and loaded weights,
proves under-budget model/cache rejection, and exercises generation, streaming,
stops, cross-thread cancellation, reuse and allocation cleanup.
CPU selects host sampling explicitly; both Metal modes select greedy provider
sampling. The reports record this choice.

| Source/path | Unique weights | Logical/cache tokens | K/V payload | Prefill logits |
| --- | ---: | --- | ---: | ---: |
| Safetensors CPU or exact Metal, four-token continuation | 538,060,032 B | 9 / 9 | 414,720 B | 983,040 B |
| Safetensors throughput, paged FP16 | 538,060,032 B | 9 / 32 | 737,280 B | 983,040 B |
| Q4_0 throughput, fixed FP32 | 75,785,472 B | 10 / 10 | 460,800 B | 983,040 B |
| Q4_0 throughput, paged/recorded FP16 | 75,785,472 B | 10 / 32 | 737,280 B | 983,040 B |

The small real-model test illustrates why paging is not automatically a smaller
cache: the pool rounds up to 32 tokens. All policy boundaries are payload counts,
not pool-reserved or total process figures. Numerical gates remain unchanged.

Reports record current model/reference/artifact hashes and the admitted storage
plans: [CPU](evidence/inference-memory-cpu-2026-11-28.json),
[exact Metal](evidence/inference-memory-exact-2026-11-28.json),
[throughput Metal](evidence/inference-memory-throughput-2026-11-28.json), and
[Q4_0 Metal](evidence/inference-memory-gguf-2026-11-28.json).

The existing-source formatting that appeared during this batch is isolated in
commit `3c1b32c`. Parsed declarations/bodies of its 33 Java files were compared
against the previous revision, allowing member/import rearrangement, and the
complete resulting tree passed verification.

The next batch extends controlled measurements to quantized inference. Broader
serving and training remain separate milestones.
