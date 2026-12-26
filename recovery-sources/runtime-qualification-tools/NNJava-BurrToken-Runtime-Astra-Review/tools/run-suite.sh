#!/usr/bin/env bash
# run-suite.sh LABEL TREE: scalar install, simd+gpu install, Metal hardware tests; one surefire summary per run.
set -uo pipefail
label=$1 tree=$2
W=<workspace>
mvn_=(mvn -B -s "$W/tools/settings.xml" "-Dmaven.repo.local=$W/m2-work" -f "$W/$tree/pom.xml")
"${mvn_[@]}" clean install > "$W/evidence/$label-scalar.log" 2>&1; echo "exit $?" >> "$W/evidence/$label-scalar.log"
python3 -I "$W/tools/surefire_summary.py" "$W/$tree" "$label-scalar" > "$W/evidence/$label-scalar-tests.json"
"${mvn_[@]}" -Psimd,gpu clean install > "$W/evidence/$label-simd-gpu.log" 2>&1; echo "exit $?" >> "$W/evidence/$label-simd-gpu.log"
python3 -I "$W/tools/surefire_summary.py" "$W/$tree" "$label-simd-gpu" > "$W/evidence/$label-simd-gpu-tests.json"
"${mvn_[@]}" -Psimd,gpu,metal -pl nnjava-backend-gpu test > "$W/evidence/$label-metal.log" 2>&1; echo "exit $?" >> "$W/evidence/$label-metal.log"
python3 -I "$W/tools/surefire_summary.py" "$W/$tree/nnjava-backend-gpu" "$label-metal" > "$W/evidence/$label-metal-tests.json"
