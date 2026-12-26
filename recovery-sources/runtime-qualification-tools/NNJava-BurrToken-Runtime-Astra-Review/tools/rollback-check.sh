#!/usr/bin/env bash
# Baseline A consumes data prepared with the BurrToken provider (rollback compatibility), then CI's routing checks on the final clone.
set -uo pipefail
W=<workspace>
M=(-B -s "$W/tools/settings.xml" "-Dmaven.repo.local=$W/m2-work")
MODEL=$HOME/.cache/expresso-bench/nnjava-reference/smollm2-135m; R=$W/evidence/route
mvn "${M[@]}" -f "$W/wt-A/pom.xml" -DskipTests clean install > "$W/evidence/A-rollback-install.log" 2>&1 || exit 1
mvn "${M[@]}" -f "$W/wt-A/examples/pom.xml" -DskipTests clean verify > "$W/evidence/A-rollback-examples.log" 2>&1 || exit 1
rm -rf "$R/A-consumes-burrtoken"
python3 -I "$W/tools/route.py" "$W/wt-A" "$W/m2-work" "$MODEL" "$R/A-consumes-burrtoken" --prepare-only "$R/D-burrtoken/survey/prepared.json" > "$R/A-consumes-burrtoken.log" 2>&1; echo "baseline consumes burrtoken data exit $?"
mkdir -p "$W/final/nnjava/.ci" && rm -rf "$W/final/nnjava/.ci/gpu-build-tools" && cp -R "$W/tmp/ci-tools-22e3d1a" "$W/final/nnjava/.ci/gpu-build-tools"
cd "$W/final/nnjava" && python3 .ci/gpu-build-tools/scripts/check-adapter-routing.py > "$W/evidence/final/check-adapter-routing.log" 2>&1; echo "check-adapter-routing exit $?"
python3 tools/check_gpu_ownership.py > "$W/evidence/final/check-gpu-ownership.log" 2>&1; echo "check_gpu_ownership exit $?"
rm -rf "$W/final/nnjava/.ci"
