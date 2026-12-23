#!/usr/bin/env bash
set -euo pipefail

# The framework resolves these released coordinates, each verified by SHA-256.
repository=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the fresh Maven repository}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

install_bundle() {
    local project=$1 artifact=$2 version=$3 expected=$4
    local archive="$artifact-$version-maven.zip"
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/ljramones/$project/releases/download/v$version/$archive" -o "$scratch/$archive"
    (cd "$scratch" && echo "$expected  $archive" | shasum -a 256 -c -)
    unzip -q "$scratch/$archive" -d "$scratch"
    cp -R "$scratch/$artifact-$version/repository/." "$repository/"
}
mkdir -p "$repository"
install_bundle dynamis-parent dynamis-parent 1.0.1 255cb2855ca4829ac965c10b99d61c046fd1b9b4b0f46ddaaade1c54ed761bff
install_bundle vectrix vectrix 5.0.0 b68f1539d3c6d378c284ad8fdbdb80ebe1d355f149e194656d60b039878902c2
install_bundle DynamisGPU dynamisgpu 2.1.0 19936979a8ec5efbef1b7175d545c3e0a5555b5527296d3f5164f8800e99eed1
# BurrToken 2.0.0 (tag v2.0.0, source 5f89191): the optional nnjava-tokenizers-burrtoken provider's only dependency.
install_bundle BurrToken burrtoken 2.0.0 02b7a9520138fdb38ef8de4db85a8c3588ef4edd4d1934f7398dc4ab6978642c
# DynamisMLKernels 0.2.1 (release commit 344549e) carries PagedKvCache.poolGeneration, which the Phase 2b replay guard
# needs; it replaces the Phase 2b build of main at 1c6fa85, an ancestor of the release.
install_bundle DynamisMLKernels dynamis-ml-kernels 0.2.1 b1542ff336a0ac9e90d463777028ab6a4beb2fd6c84de0e174666af4c23325e6
