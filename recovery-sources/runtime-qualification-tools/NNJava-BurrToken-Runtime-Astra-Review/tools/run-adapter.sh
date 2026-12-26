#!/usr/bin/env bash
# Adapter tests with the real pinned SmolLM2 profile, scalar JVM then Vector API JVM.
set -uo pipefail
W=<workspace>
tree=${1:-nnjava} label=${2:-B}
smol=$HOME/.cache/expresso-bench/nnjava-reference/smollm2-135m/tokenizer.json
for profile in scalar simd; do
  extra=(); [[ $profile == simd ]] && extra=(-Psimd)
  mvn -B -s "$W/tools/settings.xml" "-Dmaven.repo.local=$W/m2-work" -f "$W/$tree/pom.xml" "${extra[@]}" \
    -pl nnjava-tokenizers-burrtoken -am install "-Dnnjava.smollm2.tokenizer=$smol" \
    "-Dnnjava.burrtoken.receipts=$W/evidence/receipts-$label" > "$W/evidence/$label-adapter-$profile.log" 2>&1
  echo "exit $?" >> "$W/evidence/$label-adapter-$profile.log"
  python3 -I "$W/tools/surefire_summary.py" "$W/$tree/nnjava-tokenizers-burrtoken" "$label-adapter-$profile" > "$W/evidence/$label-adapter-$profile-tests.json"
done
