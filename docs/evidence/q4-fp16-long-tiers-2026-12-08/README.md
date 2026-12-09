# Q4-FP16-LONG per-tier evidence

The [decision record](../../q4-fp16-long-tiers-2026-12-08.md) explains the tiers,
gates and fixtures. Binary references, weights and model files stay outside Git.

- `summary.json`: `tools/verify_q4_fp16_long.py` output for both tiers and both
  paged policies (ordinary and recorded), with reference/classpath hashes and the
  native attention dispatch labels that identify each tier's kernel.
- `*-paged-fp16*.json`: the diagnostics-phase `InferenceBenchmark` worker reports
  behind that summary (untimed; one fresh JVM each).
- `reference-regeneration.json`: hashes of the regenerated fixtures compared with
  the 2026-11-28 originals.
- `probe/q4-fixed-fp32-kv-worker-rejection.log`: the unchanged strict gate
  rejecting Q4_0 with fixed FP32 KV on this workload (outside this gate; see the
  decision record).
- `probe/`: an untimed teacher-forced probe (`TierProbe.java`) without acceptance
  policy, its logs for the default kernels, DynamisGPU reproducible mode and two
  alternatives that were not adopted, and the experimental source change those
  alternatives needed (`alternatives-not-adopted.patch`, not in the source tree).
  The probe compiles against the classpath of the `metal-q4-paged` benchmark
  variant: `java --enable-native-access=ALL-UNNAMED [-Ddynamisgpu.reproducible=true]
  -cp CLASSES:CLASSPATH TierProbe PROVIDER POLICY MODEL.gguf REFERENCE.json`.
