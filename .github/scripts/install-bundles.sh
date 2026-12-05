#!/usr/bin/env bash
set -euo pipefail

# Both the framework and the isolated GGUF module resolve these same released coordinates.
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
install_bundle vectrix vectrix 5.0.0-alpha.2 70b2fe2cc1d1b4d83f90b865f2b1884023fcf4bd42ba8f69a517fea0303cfaca
install_bundle DynamicGPU dynamisgpu 2.0.0-alpha.2 14fbd5af515d8e9887f45f773893b361958e471ca0f67002256e4455ea34a6a3
