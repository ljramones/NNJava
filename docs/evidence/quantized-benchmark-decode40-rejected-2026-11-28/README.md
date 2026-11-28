# Rejected longer Q4_0/FP16 acceptance

This directory preserves **failed acceptance**, not an accepted performance
comparison. The main eight-token matrix and longer fixed-FP32-cache matrix have
their own accepted summaries in sibling directories.

- `partial-comparison/`: the initial four-path attempt stops at the Q4_0 paged
  worker's first logit failure. The floating reports are incomplete cohort data.
- `recorded-probe/`: a separately launched recorded worker rejects the same value.
- `rejection.json`: first violation, unchanged gate, source/reference/model hashes.
- `precision-probe.json`: untimed full-trajectory comparison; both paged policies
  have 54 violations, all greedy IDs match, and all ordinary/recorded bits agree.
- `QuantizedPrecisionProbe.java`: source for that diagnostic, independent of the
  timed worker. Compile against the classpath recorded in the accepted fixed-KV
  summary. Run with arguments `MODEL_DIR GGUF REFERENCE.json OUTPUT.json PROBE.java`
  and `--enable-native-access=ALL-UNNAMED`. The probe deliberately collects failed
  values without relabeling them as accepted benchmarks.

The reference metadata here identifies external binary assets, which stay outside
Git. No combined timing summary exists because the original launcher correctly
returned nonzero. See the [results and follow-up](../../quantized-benchmark-results-2026-11-28.md#longer-decoding-and-the-remaining-gate).
