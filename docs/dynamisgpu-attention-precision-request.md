# DynamisGPU request: explicit attention precision selection

NNJava's [investigation](quantized-precision-investigation-2026-11-28.md) separates
deliberate FP16 rounding, Metal prefill probability rounding, and whole-model
drift. Evidence uses published DynamisGPU 1.14.1 and Vectrix 4.1.0; it does not
establish the behavior of newer optimization branches.

## Requested API and contracts

- Expose an explicit attention strategy that retains **FP32 unnormalized
  probabilities** through the value product, while accepting FP16 Q/K/V and
  paged storage. Keep the matrix path available as an explicitly identified
  alternative with its actual intermediate precision documented.
- Distinguish input, accumulation, probability and output precision. In 1.14.1,
  `Precision.FP32` selects output; the Metal matrix kernel still stores `half(pj)`.
  The accuracy contract must account for that rounding and any subsequent
  rescaling. A caller should not need a capability-restricted device view to
  choose the portable probability path.
- Report the selected algorithm. Apply the strategy consistently to contiguous
  and paged prefill, decode, split/combine, and recorded execution. Explicitly
  reject unavailable requested strategies instead of changing their semantics.
- Consider FP32 queries with FP16 K/V as a separately named option. It reduces
  another rounding boundary, but NNJava's CPU control still has one violation
  against the current FP32-attention gate; this option alone is not a promised
  model-level fix.

## Verification

1. Compare matrix and portable attention on identical rounded inputs against an
   independent FP64 calculation. Cover head dimensions 64/128/256, GQA, causal
   prefixes, page tails, multiple key blocks, and output precision variants.
2. Include cancellation-heavy and small-probability rows. Publish error bounds
   that include probability rounding, rather than inferring them from output type.
3. Verify ordinary/recorded parity, live lengths and page rebuilds without float
   atomic accumulation. Preserve resource ownership and error-report behavior.
4. Rerun NNJava's pinned 512-prompt/40-token Q4_0 trajectory with the original
   reference and separately with a precision-matched reference. Retain both
   results: passing the latter must not relabel a failed FP32-comparison gate.
5. Measure any performance tradeoff only after correctness acceptance, using
   repeated forks and the same model/artifact hashes.

The retained candidate regression uses deterministic trigonometric inputs,
33 tokens, two query heads, one KV head, and dimensions 64/128. The old Metal
selection misses its FP64 rounded-input check by roughly `0.000111058` at width
64; portable attention passes `0.000002`. Candidate sources and input/model
comparisons are linked from the investigation. No change to NNJava's pinned
dependencies or current release gate is authorized by this request.
