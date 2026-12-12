#!/usr/bin/env bash
# The exact tier's CPU twin gate on one GPU backend (metal, moltenvk, lavapipe), without model fixtures: ExactTierSyntheticGate
# writes a synthetic Q4_0 Llama with SmolLM2's attention geometry, runs its trajectories in reproducible mode, and requires
# every logit row to equal ExactTierCpuTwin's byte for byte on the routes the twin computes (ExactTierGate). The fixture
# trajectory (SmolLM2-135M, 512 tokens) is gated by tools/verify_q4_fp16_long.py on the Metal runner.
# A missing result is an error of its own; a device without FUSED_FMA cannot run the exact tier (C2.4) and fails here.
set -euo pipefail
backend=$1
case "$backend" in
  metal) profile=metal; platform=METAL; loader=() ;;
  moltenvk|lavapipe) profile=vulkan; platform=VULKAN; loader=("-Ddynamisgpu.vk.loader=${VK_LOADER:?}") ;;
  *) echo "Unknown GPU backend $backend" >&2; exit 2 ;;
esac
out=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/exact-tier-twin.XXXXXX")

# The twin and the gate are nnjava-benchmarks test classes; the device runtime is nnjava-backend-gpu's hardware profile.
mvn -B -ntp -pl nnjava-benchmarks,nnjava-backend-gpu -am "-Pgpu,benchmarks,$profile" -DskipTests test-compile \
  org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.includeScope=test \
  -Dmdep.outputFile=target/exact-tier-twin-cp.txt
classpath="nnjava-benchmarks/target/test-classes:nnjava-benchmarks/target/classes"
classpath+=":$(cat nnjava-benchmarks/target/exact-tier-twin-cp.txt):$(cat nnjava-backend-gpu/target/exact-tier-twin-cp.txt)"

status=0
java -Xms256m -Xmx4g --enable-native-access=ALL-UNNAMED -Ddynamisgpu.reproducible=true "-Dnnjava.twin.backend=$platform" \
  "${loader[@]}" -cp "$classpath" org.dynamisengine.nn.bench.ExactTierSyntheticGate "$out" || status=$?
if [[ ! -f "$out/exact-tier-twin.json" ]]; then
  echo "The exact tier's twin gate wrote no result on $backend (exit status $status): it did not run or failed before deciding" >&2
  exit 1
fi
python3 - "$out/exact-tier-twin.json" "$status" "$backend" <<'PYTHON'
import json
import sys
result, status, backend = json.load(open(sys.argv[1])), int(sys.argv[2]), sys.argv[3]
if status != (0 if result["passed"] else 1):
    raise SystemExit(f"The twin gate's exit status {status} contradicts its result passed={result['passed']}")
for r in result["results"]:
    print(f"{r['name']}: {'passed' if r['passed'] else 'FAILED'}, {r['identical_rows']} / {r['rows']} rows byte-identical to the "
          f"CPU twin; C2.4 {r['c24_kernels']}; lowest SiLU input {r['lowest_silu_input']:.3f}, gap inputs {r['silu_gap_inputs']}")
if not result["passed"]:
    raise SystemExit(f"The exact tier's twin gate failed on {backend}")
print(f"Exact tier twin gate passed on {backend}: {result['trajectories']} trajectories")
PYTHON
