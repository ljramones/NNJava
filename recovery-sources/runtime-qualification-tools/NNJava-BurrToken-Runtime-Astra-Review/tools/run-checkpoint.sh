#!/usr/bin/env bash
# One checkpoint: full suite (scalar, simd+gpu, metal), real-profile adapter tests, tooling tests, data route, Metal conformance.
set -uo pipefail
W=<workspace>
label=$1 tree=$2
bash "$W/tools/run-suite.sh" "$label" "$tree"; echo "suite exit $?"
bash "$W/tools/run-adapter.sh" "$tree" "$label"; echo "adapter exit $?"
DYNAMISGPU_TOOLS=$W/../dgpu-tools-5b6fa5a/scripts bash "$W/tools/run-pytools.sh" "$tree" > "$W/evidence/$label-pytools.log"; echo "pytools: $(tail -1 "$W/evidence/$label-pytools.log")"
bash "$W/tools/route-branch.sh" "$tree" "$label"
bash "$W/tools/run-conformance.sh" "$label:$tree"; echo "conformance exit $?"
