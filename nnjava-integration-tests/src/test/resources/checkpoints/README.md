# Large version-1 checkpoint fixture

`large-v1.nnj` was written with the unbuffered codec installed from `c1195b2`,
before buffering was introduced. SHA-256:
`7dd6b1e8f2a551f4ad5b09e575176c437eb53c9ae07a0cf1833ace7ccf851ad4`.

Its 20,001 FP32 values follow `(i % 127 - 63) * .125f`. The archive also contains
INT32, BOOL, FP16 and BF16 storage, a tied alias, module metadata and neutral
component state. Its 80,309 bytes cross the codec's 64-KiB buffering boundary.
The compatibility test reads and rewrites identical bytes, then checks corruption
and truncation around that boundary.
