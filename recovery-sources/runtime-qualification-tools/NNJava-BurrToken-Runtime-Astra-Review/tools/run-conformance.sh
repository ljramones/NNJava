#!/usr/bin/env bash
# CI's Metal conformance (hardware suite with executed floor + exact-tier twin gate) on each listed tree, in order.
set -uo pipefail
W=<workspace>
export MAVEN_ARGS="-s $W/tools/settings.xml -Dmaven.repo.local=$W/m2-work" TMPDIR=$W/tmp
for spec in "$@"; do
  label=${spec%%:*} tree=${spec#*:}
  (cd "$W/$tree" && bash .github/scripts/gpu-conformance.sh metal fidelity) > "$W/evidence/$label-conformance-metal.log" 2>&1
  echo "exit $?" >> "$W/evidence/$label-conformance-metal.log"
done
