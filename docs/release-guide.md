# Inference v1 candidate packaging

The release tooling prepares and verifies a **local candidate or final bundle**; publication is a separate step.
Development is `0.2.0-SNAPSHOT`; the candidate version is `0.2.0-rc1`.
The [compatibility manifest](../release/manifest.json) is the checked inventory
of 18 Maven artifacts, their 16 explicit JPMS modules, dependency pins and runtime
isolation boundaries. It includes the examples module. Integration tests,
benchmarks and the standalone GGUF experiment are development artifacts.

## Current acceptance boundary

Java 25, Vectrix 5.0.0, DynamisGPU 2.1.0 and DynamisMLKernels 0.2.1 are pinned (0.2.0 for the released 0.2.0);
the optional tokenizer provider pins BurrToken 2.0.0.
Standard bias-free Llama safetensors load into FP32; the explicit GGUF adapter
supports Q4_0 and mixed F32/F16 matrices. Tokenizers must match the supplied
checkpoint; supported ByteLevel/GPT-2 inputs do not imply general SentencePiece
compatibility.

CPU scalar/SIMD and Metal exact/throughput paths have documented independent
reference acceptance. Floating FP16 paging/recording passes its selected
workloads. Longer **Q4_0 with FP16 paging/recording** is accepted per numerical
tier ([`Q4-FP16-LONG`](q4-fp16-long-tiers-2026-12-08.md), closed): the throughput
tier against the FP32-attention oracle within a documented 0.050 bound (derived from the spread across summation
orders), and the
exact tier (DynamisGPU reproducible mode) against a declared precision-matched
reference with the strict gate. Native Vulkan, broader model families and full
GPU training are unqualified. The manifest records those distinctions instead of
treating compilation as hardware/model acceptance.

Final stable versions are refused while required gates remain open. Candidate
packaging does not waive gates, substitute a diagnostic reference, change
production kernels or publish anything.

## Build a reviewable candidate

Requires Java 25, Maven and Python 3.12+. Acquire the published numerical Maven
bundles as described in [module migration](module-migration.md). Commit the
packaging changes first: the builder uses `git archive` of the selected commit,
not uncommitted working-tree files.

Outputs under `target/` are disposable build artifacts and a later root
`mvn clean` removes them. Copy a qualified ZIP to a retained location before
cleaning, or choose an output directory outside the build tree.

```sh
python3 tools/package_release.py --version 0.1.0-rc1 \
  --output target/release-rc1 --metal --offline
python3 tools/verify_release.py \
  --bundle target/release-rc1/nnjava-0.1.0-rc1-maven.zip \
  --output target/release-rc1-consumers --metal
```

Omit `--metal` on hosts without Metal. Omit `--offline` when Maven needs to acquire
plugins/dependencies. Use fresh output directories; existing builds are not
overwritten. `--ref COMMIT` selects another committed source revision.

The builder changes NNJava versions only in an isolated source copy. External
numerical versions and independent consumer-project versions remain intact. It
runs the full reactor with source/Javadoc attachments, installs the candidate
into the normal local Maven cache, and builds the standalone consumers. The
working checkout's POM versions are unchanged. The staged source and POM rewrite
inventory identify this version transformation explicitly.

The ZIP includes a Maven-layout repository, primary JARs/POMs, sources/Javadocs,
per-file SHA-256 sidecars, `SHA256SUMS`, staged `source.zip`, build provenance,
compatibility metadata and a checked installer. The POM license inherited from
`dynamis-parent` is Apache-2.0; the corresponding text accompanies the bundle and
production JARs. Upstream numerical dependencies stay in their own distributions.
The SCM URL points to NNJava and the staged SCM tag identifies the source commit.

## Fresh consumer verification

The verifier extracts and checks the ZIP, then installs all 18 candidate artifacts
into an initially empty Maven repository. Its file mirror reads already acquired
upstream dependencies/plugins from the normal cache. It compiles the consumers
from the **bundled source**, runs JPMS isolation checks and the packaged examples
catalog, and compares every installed POM/JAR/source/Javadoc against the bundle.
No NNJava snapshots may appear in the fresh repository.

The optional Metal run also executes both providers and the independent tiny
Q4_0 consumer. Large-model acceptance evidence remains separately pinned and
recorded; these packaging checks do not replace it. `report.json` records the
bundle hash, source commit, commands and installed artifact hashes.

Users can extract the bundle and run:

```sh
python3 install.py                         # verify and install into ~/.m2/repository
python3 install.py --repository /tmp/nnjava-repository
python3 install.py --dry-run               # inspect exact local installation commands
```

Installer arguments are passed directly to Maven without shell interpolation.
It verifies all indexed payloads before installing. Source/Javadoc classifiers
are installed with each primary artifact. Signing, tagging and remote deployment
are separate release steps.

Select candidate coordinates explicitly in consuming applications. For example,
import `org.dynamisengine:nnjava-bom:0.2.0-rc1`, then add `nnjava-inference` and
the chosen provider without separate NNJava versions. `nnjava` is the CPU
convenience starter; `nnjava-examples` contains the runnable catalog. Development
README examples using `0.2.0-SNAPSHOT` describe the working branch; use the
candidate version when consuming this bundle.

The [local qualification record](release-candidate-validation-2026-11-28.md)
records the audited candidate, fresh-repository installation and pinned real-model
checks. The [per-tier Q4_0/FP16 record](q4-fp16-long-tiers-2026-12-08.md) closes the
last required numerical gate.

## Final release

A final version (no prerelease suffix) is built the same way once every required gate in the manifest is closed. The builder refuses it otherwise. For 0.2.0 (2026-12-12; 0.1.0 on 2026-12-09 the same way):

```sh
python3 tools/package_release.py --version 0.2.0 --ref COMMIT --output OUT-A --metal
python3 tools/package_release.py --version 0.2.0 --ref COMMIT --output OUT-B --metal
cmp OUT-A/nnjava-0.2.0-maven.zip OUT-B/nnjava-0.2.0-maven.zip      # reproducible: identical bytes
python3 tools/verify_release.py --bundle OUT-A/nnjava-0.2.0-maven.zip --output OUT-VERIFY --metal
```

With `--metal` the builder refuses any skipped test. That includes the real-checkpoint test `GpuLlama31CheckpointHardwareTest`, so supply the Llama 3.1 8B Instruct Q4_K_M checkpoint through Maven, for example `MAVEN_ARGS="-Dnnjava.test.gguf=/path/to/model.gguf"`. `MAVEN_ARGS="-Dmaven.repo.local=..."` keeps the builds in an isolated repository; pass the same repository to the verifier as `--cache-repository`. Don't run the builder under `scripts/with-benchmark-lock.py`: its own lock tests expect no inherited lock. Run it when no other GPU work is active.

The verified ZIP and its `.sha256` are attached to the GitHub release `v0.2.0`, tagged at `COMMIT`. Consumers install it with `python3 install.py` after the Vectrix 5.0.0, DynamisGPU 2.1.0 and DynamisMLKernels 0.2.0 bundles.

## CI and publication

The manual `release-candidate.yml` workflow builds a portable candidate and runs
fresh-repository consumers with read-only repository permissions. It uploads CI
artifacts; it does not create a GitHub release or deploy to Maven Central. Native
Metal and large-model evidence must be supplied separately.

Before final publication, close the required numerical acceptance gate, rerun
its original reference checks, choose the final version, verify the final bundle
with fresh consumers, and review the compatibility/migration notes. Publication
credentials, signatures and a release destination have not been configured here.
