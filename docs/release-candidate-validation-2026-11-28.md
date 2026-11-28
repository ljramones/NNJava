# NNJava 0.1.0-rc1 local qualification — 2026-11-28

The candidate bundle is built and locally verified. It is **unpublished** and
**not eligible for final release**: the existing longer Q4_0/FP16 numerical gate
remains mandatory and open. No tolerance, acceptance reference or production
numerical kernel changes accompany this packaging work.

## Candidate identity

- Source revision: `0042aa443acf5af8a558845e16b11cf397228917`.
- Version: `0.1.0-rc1`; the working branch retains `0.1.0-SNAPSHOT`.
- Local ZIP: `target/release-rc1-verified/nnjava-0.1.0-rc1-maven.zip`.
- SHA-256: `b6ff7f92a29cc9b95d1ead9b0e3e91011dd1142588cf539655cc7b2aac8e3df5`.
- Java 25.0.4, Vectrix 4.1.0 and DynamisGPU 1.14.1 on Apple M4 Max.

The build starts with a committed Git archive, stages NNJava coordinate changes
outside the working checkout, and attaches sources/Javadocs. The compatibility
manifest and release notes keep accepted, limited and unqualified paths explicit.
The inherited Apache-2.0 license text is included in the bundle and primary JARs.

## Packaging and consumer results

All **372 Java tests** pass with zero failures, errors or skips in the staged
native Metal build. All **16 portable Python tests** pass in that staged source;
the three pinned-reference Python tests also pass separately.

The audited ZIP contains **18 Maven artifacts**, including 16 explicit JPMS JARs,
the parent and BOM. All 66 primary POM/JAR/source/Javadoc payloads install into an
initially empty repository and match the bundle hashes. No NNJava snapshots are
resolved. Upstream dependencies/plugins come from a file mirror of the acquired
cache; numerical libraries and large model assets are not redistributed.

Consumers compile from the bundled, version-staged source. Their checks cover
training, model restore/cached inference, generation-only use, tokenizer/format
isolation, the optional text facade, both Metal providers and the independent
tiny Q4_0 fixture. The installed examples module lists the full runnable catalog.
The installer regression verifies that direct Python invocation does not create
unindexed bytecode inside its own checksummed bundle.

## Candidate real-model acceptance

Additional checks use only candidate runtime JARs from the fresh repository,
with the pinned external SmolLM2-135M assets and independent references. Text
workflow reports verify source/tokenizer hashes, explicit sampling, memory
preflight, streaming, stopping, cross-thread cancellation, reuse and cleanup.
Their NNJava artifact hashes match this candidate's audited JARs.

| Path | Reference logit values | Maximum absolute error |
| --- | ---: | ---: |
| CPU plain | 737,280 | 0.0001654625 |
| CPU SIMD | 737,280 | 0.0001654625 |
| Metal exact | 737,280 | 0.0001654625 |
| Metal throughput, floating FP16 paging/recording | 737,280 | 0.0128177404 |

The real Q4_0 consumer additionally passes **1,228,800** values across full,
fixed-cache, paged and recorded **short** workloads. The selected FP16-input gate
and exact token expectations remain unchanged. This does not qualify its known
failing longer paged workload.

The longer Q4_0/fixed-FP32-cache candidate smoke passes 1,966,080 reference logits
per worker for a 512-token prompt and 40 generated tokens. It is a single-fork
acceptance smoke, not a new performance baseline. The candidate's paged variant
still rejects at zero-based step 9, logit 44812, and produces no accepted summary.
The [precision investigation](quantized-precision-investigation-2026-11-28.md)
continues to govern that unresolved release requirement.

## Evidence and next gate

[Build metadata](evidence/release-candidate-2026-11-28/build-info.json),
[fresh consumer verification](evidence/release-candidate-2026-11-28/consumer-report.json),
real-model reports/logs and the
[qualification receipt](evidence/release-candidate-2026-11-28/verification.json)
retain source/artifact/reference hashes and commands. Binary distributions remain
under `target/`, outside Git.

The manual CI workflow is prepared but its hosted execution is not claimed by
this local record. Close the numerical requirement before selecting and qualifying
a final version. Signing, tagging and publication remain separate steps.
