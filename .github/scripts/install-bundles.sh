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
install_bundle vectrix vectrix 4.1.0 ec7321e0e8c98859a84167aec7307f6880d1246f1b096841cee627be6c47abc8
install_bundle DynamicGPU dynamisgpu 1.17.0 3a036b2a05304f46b6f7343182e62f55b81fbfc849b9971469a24aea10b49804
