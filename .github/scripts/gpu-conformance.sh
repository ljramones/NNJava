#!/usr/bin/env bash
set -euo pipefail
backend=$1
mode=$2
case "$backend" in
  metal) profile=metal; loader=() ;;
  moltenvk|lavapipe) profile=vulkan; loader=("-Ddynamisgpu.vk.loader=${VK_LOADER:?}") ;;
  *) echo "Unknown GPU backend $backend" >&2; exit 2 ;;
esac

mvn -B -ntp -pl nnjava-backend-vectrix-gpu -am "-Pgpu,$profile" "${loader[@]}" \
  '-Dtest=*HardwareTest' -Dsurefire.failIfNoSpecifiedTests=false test
# A missing backend profile must not turn a hardware run into a successful empty suite.
python3 - <<'PYTHON'
from pathlib import Path
import xml.etree.ElementTree as ET
reports = Path("nnjava-backend-vectrix-gpu/target/surefire-reports").glob("TEST-*HardwareTest.xml")
executed = sum(1 for f in reports for case in ET.parse(f).iter("testcase") if case.find("skipped") is None)
if not executed:
    raise SystemExit("No NNJava hardware test executed")
print(f"Executed {executed} NNJava adapter tests")
PYTHON
