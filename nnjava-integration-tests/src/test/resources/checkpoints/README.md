# Large version-1 checkpoint fixture

`large-v1.nnj` was written with the unbuffered codec installed from `c1195b2`,
before buffering was introduced. SHA-256:
`7dd6b1e8f2a551f4ad5b09e575176c437eb53c9ae07a0cf1833ace7ccf851ad4`.

Its 20,001 FP32 values follow `(i % 127 - 63) * .125f`. The archive also contains
INT32, BOOL, FP16 and BF16 storage, a tied alias, module metadata and neutral
component state. Its 80,309 bytes cross the codec's 64-KiB buffering boundary.
The compatibility test reads and rewrites identical bytes, then checks corruption
and truncation around that boundary.

## Mixed storage boundary fixture

`mixed-types-v1.nnj` was generated with the unchanged scalar-element codec from
the installed `nnjava-io` JAR SHA-256
`1297f9e87a6442e293848abd1b12f9df6dd487e086d0f721e956e327d6fa69b1`
(library source through `988f17c`). Fixture SHA-256:
`021f3b26dbcd42de87d2ce4450e24e572e6a839f898487abc4c09edbe4feece1`.

The 524,612 bytes cross 64-KiB boundaries in every storage type and cover all
65,536 raw FP16/BF16 patterns, FP32 NaN canonicalization, signed zero, subnormals,
infinities, INT32 wraparound, BOOL, empty/scalar tensors, aliases, component state
and modified-UTF metadata. `ArchiveFixtureWriter.java.txt` records the producer;
copy it to `ArchiveFixtureWriter.java` and run with the preserved IO/core/NN/formats
module path and `--add-modules org.dynamisengine.nn.io`. Use the original JAR
when regenerating this compatibility oracle.
