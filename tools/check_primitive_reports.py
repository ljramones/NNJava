"""Require the pre-move hardware coverage for the selected backend and mode."""
from pathlib import Path
import sys
import json
import xml.etree.ElementTree as ET

backend, mode = sys.argv[1:]
minimum = {"metal": {"fidelity": 132, "validation": 130},
           "moltenvk": {"fidelity": 124, "validation": 122},
           "lavapipe": {"fidelity": 124, "validation": 122}}[backend][mode]
reports = Path("nnjava-gpu-primitives/target/surefire-reports")
fixed = json.loads(Path("tools/fixed-gpu-baseline.json").read_text())["methods"]
fixed_classes = {key.split(".")[0] for key in fixed}
cases = [case for p in reports.glob("TEST-org.dynamisengine.nn.gpu.primitives.*.xml")
         if p.stem.rsplit(".", 1)[-1] not in fixed_classes
         for case in ET.parse(p).iter("testcase")]
passed = sum(not any(case.find(t) is not None for t in ("skipped", "error", "failure")) for case in cases)
print(f"{backend} {mode}: {passed} passed, {len(cases)} total primitive cases; pre-move {minimum}/247")
if passed < minimum or len(cases) < 247:
    sys.exit("The primitive conformance run lost coverage")
