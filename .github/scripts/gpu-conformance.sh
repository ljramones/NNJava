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

mvn -B -ntp -pl nnjava-backend-vectrix-gpu -am "-Pgpu,$profile" "${loader[@]}" \
  '-Dtest=*HardwareTest' -Dsurefire.failIfNoSpecifiedTests=false test
# A missing backend profile must not turn a hardware run into a successful empty suite.
python3 - <<'PYTHON'
from pathlib import Path
import xml.etree.ElementTree as ET
reports = Path("nnjava-backend-vectrix-gpu/target/surefire-reports").glob("TEST-*HardwareTest.xml")
cases = [case for report in reports for case in ET.parse(report).iter("testcase")]
executed = sum(case.find("skipped") is None for case in cases)
overflow = [case for case in cases if case.get("classname", "").endswith(".GpuBatchedGradientHardwareTest")
            and case.get("name") == "oversizedFiniteNormRetainsDoublePrecisionOverflowRecovery"]
if len(overflow) != 1 or any(overflow[0].find(tag) is not None for tag in ("skipped", "error", "failure")):
    raise SystemExit("The finite norm overflow regression must pass on the selected backend")
print("Passed GpuBatchedGradientHardwareTest.oversizedFiniteNormRetainsDoublePrecisionOverflowRecovery")
if not executed:
    raise SystemExit("No NNJava hardware test executed")
print(f"Executed {executed} of {len(cases)} NNJava adapter tests")
PYTHON
