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

case "$backend" in
  metal) suite=MetalAttentionTest; property=compute.metal.required ;;
  *) suite=VulkanAttentionTest; property=compute.vulkan.required ;;
esac
primitive_args=(-B -ntp -Pgpu -pl nnjava-gpu-primitives -am "${loader[@]}" "-D$property=true")
routing=()
if [[ "$mode" == fidelity ]]; then
  routing=("-Ddynamisgpu.routingTable=$backend")
fi
fixed_backend=VULKAN
if [[ "$backend" == metal ]]; then fixed_backend=METAL; fi
mvn "${primitive_args[@]}" "${routing[@]}" "-Dnn.gpu.backend=$fixed_backend" test
python3 tools/check_fixed_conformance.py "$backend"
python3 tools/check_primitive_reports.py "$backend" "$mode"

for variant in compact staged; do
  mvn "${primitive_args[@]}" "-Dtest=$suite" -Dsurefire.failIfNoSpecifiedTests=false \
    "-Ddynamisgpu.test.attention.$variant=true" test
done

if [[ "$backend" == moltenvk ]]; then
  mvn "${primitive_args[@]}" -Dcompute.metal.required=true \
    -Dtest=CrossBackendPrimitivesTest -Dsurefire.failIfNoSpecifiedTests=false test
fi

if [[ "$backend" == metal && "$mode" == fidelity ]]; then
  python3 tools/build_gpu_shaders.py --check
fi

# The reusable workflow holds the shared host benchmark lock for this invocation.
if [[ "$mode" == fidelity && "$backend" != lavapipe ]]; then
  python3 "$DYNAMISGPU_TOOLS/benchmark-host-state.py"
  mvn -B -ntp -Pgpu -pl nnjava-gpu-primitives -am "${loader[@]}" \
    "-Dtest=${suite}#benchmark+m4MaxPreferredAttentionPipelines" -Dsurefire.failIfNoSpecifiedTests=false \
    "-D$property=true" -Dgemm.benchmark=true -Ddynamisgpu.attention.fidelityGate=true test
  python3 - "$suite" <<'PYTHON'
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

reports = Path("nnjava-gpu-primitives/target/surefire-reports")
report, = reports.glob("TEST-*." + sys.argv[1] + ".xml")
cases = list(ET.parse(report).iter("testcase"))
required = {"benchmark", "m4MaxPreferredAttentionPipelines"}
if {c.get("name") for c in cases} != required or any(
        c.find(tag) is not None for c in cases for tag in ("error", "failure", "skipped")):
    raise SystemExit(f"Missing or unsuccessful attention gates in {report}")
print(f"{sys.argv[1]} passed the 2048-token timing and preferred-pipeline dispatch checks")
PYTHON
fi
