#!/usr/bin/env bash
# Clean final build: fresh clone of the integration branch, empty Maven repository populated only by the verified
# bundles for org.dynamisengine (CI's group filter), CI's CPU and portable GPU steps, then an external consumer.
set -uo pipefail
W=<workspace>
# Optional: clean-final.sh BRANCH LABEL builds another branch into final-LABEL without touching the first run.
branch=${1:-integration/burrtoken-runtime-refresh} suffix=${2:+-$2}
F=$W/final$suffix E=$W/evidence/final$suffix
rm -rf "$F" "$E"; mkdir -p "$F" "$E"
step() { local name=$1; shift; "$@" > "$E/$name.log" 2>&1; local rc=$?; echo "$name exit $rc" | tee -a "$E/steps.txt"; return $rc; }
git clone -q --no-hardlinks -b "$branch" "$W/nnjava" "$F/nnjava" || exit 1
git -C "$F/nnjava" rev-parse HEAD > "$E/commit.txt"
repo=$F/repository; mkdir -p "$repo/.remoteRepositoryFilters"
printf '%s\n' '*' '!org.dynamisengine' '!org.animis' '!com.cognitivedynamics' > "$repo/.remoteRepositoryFilters/groupId-third-party.txt"
printf '<settings><mirrors><mirror><id>third-party</id><mirrorOf>*</mirrorOf><url>https://repo.maven.apache.org/maven2</url></mirror></mirrors></settings>\n' > "$F/settings.xml"
export MAVEN_REPOSITORY=$repo TMPDIR=$W/tmp
export MAVEN_OPTS="-Dmaven.repo.local=$repo -Daether.remoteRepositoryFilter.groupId=true"
export MAVEN_ARGS="--settings $F/settings.xml"
cd "$F/nnjava"
step bundles bash .github/scripts/install-bundles.sh || exit 1
step scalar-install mvn -B clean install || exit 1
python3 -I "$W/tools/surefire_summary.py" "$F/nnjava" final-scalar > "$E/scalar-tests.json"
step pytools env DYNAMISGPU_TOOLS="$W/../dgpu-tools-5b6fa5a/scripts" python3 -m unittest discover -s tools -p 'test_*.py' -v
step examples mvn -B -f examples/pom.xml verify
step module-consumers python3 tools/verify_module_consumers.py --repository "$MAVEN_REPOSITORY"
step gpu-portable-install mvn -B -Pgpu clean install
step simd-install mvn -B -Psimd clean install
python3 -I "$W/tools/surefire_summary.py" "$F/nnjava" final-simd > "$E/simd-tests.json"
cp -R "$W/tools/consumer" "$F/consumer" && cd "$F/consumer"
step consumer-package mvn -B package
step consumer-classpath mvn -B dependency:build-classpath -Dmdep.outputFile="$F/consumer/runtime.txt" -Dmdep.includeScope=runtime
tok=$HOME/.cache/expresso-bench/nnjava-reference/smollm2-135m/tokenizer.json
step consumer-module-path java -p "target/classes:$(cat runtime.txt)" -m example.burrtoken.consumer/example.Main "$tok"
step consumer-class-path java -cp "target/classes:$(cat runtime.txt)" example.Main "$tok"
cp runtime.txt "$E/consumer-runtime.txt"
(cd "$repo" && find org/dynamisengine -name '*.jar' -o -name '*.pom' | sort | xargs shasum -a 256) > "$E/dynamis-artifacts.sha256"
echo done
