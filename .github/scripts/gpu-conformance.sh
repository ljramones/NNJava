#!/usr/bin/env bash
set -euo pipefail
backend=$1
mode=$2
case "$backend" in
  metal) profile=metal; loader=() ;;
  moltenvk|lavapipe) profile=vulkan; loader=("-Ddynamisgpu.vk.loader=${VK_LOADER:?}") ;;
  *) echo "Unknown GPU backend $backend" >&2; exit 2 ;;
esac

if [[ "$backend" == lavapipe ]]; then
  dpkg-query -W mesa-vulkan-drivers
  vulkaninfo --summary | grep -E 'deviceName|driverInfo'
fi

mvn -B -ntp -pl nnjava-backend-gpu -am "-Pgpu,$profile" "${loader[@]}" \
  '-Dtest=*HardwareTest' -Dsurefire.failIfNoSpecifiedTests=false test
# A missing backend profile must not turn a hardware run into a successful empty suite.
python3 - <<'PYTHON'
from pathlib import Path
import xml.etree.ElementTree as ET
reports = Path("nnjava-backend-gpu/target/surefire-reports").glob("TEST-*HardwareTest.xml")
cases = [case for report in reports for case in ET.parse(report).iter("testcase")]
executed = sum(case.find("skipped") is None for case in cases)
overflow = [case for case in cases if case.get("classname", "").endswith(".GpuBatchedGradientHardwareTest")
            and case.get("name") == "oversizedFiniteNormRetainsDoublePrecisionOverflowRecovery"]
if len(overflow) != 1 or any(overflow[0].find(tag) is not None for tag in ("skipped", "error", "failure")):
    raise SystemExit("The finite norm overflow regression must pass on the selected backend")
print("Passed GpuBatchedGradientHardwareTest.oversizedFiniteNormRetainsDoublePrecisionOverflowRecovery")
sum_cases = {"exactSumUsesBlasOrder", "throughputSumUsesReduceOrder"}
verified_sums = {c.get("name") for c in cases if c.get("classname", "").endswith(".GpuNeuralHardwareTest")
                 and c.get("name") in sum_cases and all(c.find(t) is None for t in ("error", "failure", "skipped"))}
if verified_sums != sum_cases:
    raise SystemExit(f"Missing SUM order checks: {sum_cases - verified_sums}")
print("SUM route regressions passed: exact 0, throughput 1 (two additions to the adapter suite)")
if not executed:
    raise SystemExit("No NNJava hardware test executed")
print(f"Executed {executed} of {len(cases)} NNJava adapter tests")
PYTHON

# The exact tier (reproducible mode): every logit row byte-identical to the CPU twin, on a synthetic model.
bash .github/scripts/exact-tier-twin.sh "$backend"

# The kernels' own conformance (fixed-order baselines, shader rebuild and attention timing gates) runs in
# DynamisMLKernels; this script covers NNJava's GPU adapter on each backend.
