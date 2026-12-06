"""Reconcile each moved fixed-order test method with the Vectrix 3ae211f reports."""
from collections import Counter
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

backend = sys.argv[1]
root = Path(__file__).resolve().parents[1]
baseline = json.loads((root / "tools/fixed-gpu-baseline.json").read_text())
expected = Counter(baseline["methods"])
# One ignored target is still covered in specialRowsMatch. Invalid unsigned targets now
# fail submission, tested independently for each backend, forward and backward.
extra = "GpuLossTest.outOfVocabularyFailsSubmission"
expected[extra] = expected["GpuLossTest.specialRowsMatch"]
special = "GpuNnTwinsTest.pointwiseSpecialValues"
# Four alias layouts on each of the reference and hardware backends in this job.
expected[special] = 8
classes = {key.split(".")[0] for key in expected}
observed = Counter()
skips = []
failures = []
reports = root / "nnjava-gpu-primitives/target/surefire-reports"
for path in sorted(reports.glob("TEST-*.xml")):
    suite = ET.parse(path).getroot()
    cls = suite.attrib["name"].rsplit(".", 1)[-1]
    if cls not in classes:
        continue
    for case in suite.iter("testcase"):
        key = cls + "." + case.attrib["name"].split("(")[0].split("[")[0]
        observed[key] += 1
        if case.find("skipped") is not None:
            skips.append(key)
        if case.find("error") is not None or case.find("failure") is not None:
            failures.append(key)
expected_skips = baseline.get("skips", {}).get(backend, [])
if observed != expected or sorted(skips) != expected_skips or failures:
    raise SystemExit(f"{backend}: missing {expected - observed}, extra {observed - expected}, "
                     f"skips {skips} expected {expected_skips}, failures {failures}")
print(f"{backend}: 3ae211f {sum(baseline['methods'].values())} + {observed[extra]} invalid-target + {observed[special]} binary32 special-value cases "
      f"= {observed.total()} total, {observed.total()-len(skips)} passed, {len(skips)} skipped")
