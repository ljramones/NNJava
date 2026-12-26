#!/usr/bin/env bash
# Baseline A: install, build the examples, run the legacy route. Everything stays in the private repository.
set -euo pipefail
W=<workspace>
M=(-B -s "$W/tools/settings.xml" "-Dmaven.repo.local=$W/m2-work")
MODEL=$HOME/.cache/expresso-bench/nnjava-reference/smollm2-135m
mvn "${M[@]}" -f "$W/wt-A/pom.xml" -DskipTests clean install > "$W/evidence/A-route-install.log" 2>&1
mvn "${M[@]}" -f "$W/wt-A/examples/pom.xml" -DskipTests clean verify > "$W/evidence/A-route-examples.log" 2>&1
rm -rf "$W/evidence/route/A-legacy"; mkdir -p "$W/evidence/route"
python3 -I "$W/tools/route.py" "$W/wt-A" "$W/m2-work" "$MODEL" "$W/evidence/route/A-legacy" > "$W/evidence/route/A-legacy.log" 2>&1
echo "baseline route done"
