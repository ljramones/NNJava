#!/usr/bin/env bash
set -euo pipefail

# A fresh repository and a filtered mirror keep engine artifacts on pinned GitHub bundles.
build_dir=$(mktemp -d "$RUNNER_TEMP/maven.XXXXXXXX")
repo="$build_dir/repository"
# This Maven version supports an allow-all rule with group exclusions.
archive=apache-maven-3.10.2-bin.tar.gz
third_party_central=https://repo.maven.apache.org/maven2
if ! curl -fsSL --retry 2 -o "$build_dir/$archive" "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/3.10.2/$archive"; then
  curl -fsSL --retry 3 -o "$build_dir/$archive" "https://archive.apache.org/dist/maven/maven-3/3.10.2/binaries/$archive"
  third_party_central=https://maven-central.storage-download.googleapis.com/maven2
fi
(cd "$build_dir" && echo "57d2db6b37e7582119137ade544557bba741b29e62109ef81539a2bdfd6d0e641fdd5d8edb014af1816d0510deac6fac8f347433b3a1aa36316ba85aa77b8119  $archive" | shasum -a 512 -c -)
tar -xzf "$build_dir/$archive" -C "$build_dir"
echo "$build_dir/apache-maven-3.10.2/bin" >> "$GITHUB_PATH"
filters="$repo/.remoteRepositoryFilters"
mkdir -p "$filters"
printf '%s\n' '*' '!org.dynamisengine' '!org.animis' '!com.cognitivedynamics' > "$filters/groupId-third-party.txt"
printf '<settings><mirrors><mirror><id>third-party</id><mirrorOf>*</mirrorOf><url>%s</url></mirror></mirrors></settings>\n' "$third_party_central" > "$repo/ci-settings.xml"
echo "MAVEN_REPOSITORY=$repo" >> "$GITHUB_ENV"
echo "MAVEN_OPTS=${MAVEN_OPTS:-} -Dmaven.repo.local=$repo -Daether.remoteRepositoryFilter.groupId=true" >> "$GITHUB_ENV"
echo "MAVEN_ARGS=--settings $repo/ci-settings.xml" >> "$GITHUB_ENV"

cd "$build_dir"
install_bundle() {
    local slug=$1 tag=$2 directory=$3 sha=$4
    local archive="$directory-maven.zip"
    curl -fsSL --retry 3 -o "$archive" "https://github.com/$slug/releases/download/$tag/$archive"
    echo "$sha  $archive" | shasum -a 256 -c -
    unzip -q "$archive"
    cp -R "$directory/repository/." "$repo/"
}

install_bundle ljramones/dynamis-parent v1.0.1 dynamis-parent-1.0.1 255cb2855ca4829ac965c10b99d61c046fd1b9b4b0f46ddaaade1c54ed761bff
install_bundle ljramones/vectrix v4.1.0 vectrix-4.1.0 ec7321e0e8c98859a84167aec7307f6880d1246f1b096841cee627be6c47abc8
if [[ "${1:-}" == gpu ]]; then
    install_bundle ljramones/DynamicGPU v1.14.1 dynamisgpu-1.14.1 2ad6c96b30784c47902ac55418bda9ba23c505714822d923cfa10b30a899eefd
fi
