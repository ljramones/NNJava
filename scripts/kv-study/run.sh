#!/bin/sh
set -eu
cd "$(dirname "$0")"
vectrix_version=${1:-5.0.0-alpha.1}
vectrix_repo=${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the repository seeded with release bundles}/org/dynamisengine
classpath="$vectrix_repo/vectrix-ml/$vectrix_version/vectrix-ml-$vectrix_version.jar:$vectrix_repo/vectrix-core/$vectrix_version/vectrix-core-$vectrix_version.jar"
exec java -Xmx512m -cp "$classpath" KvCodecComparison.java
