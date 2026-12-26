#!/usr/bin/env python3
"""Summarize surefire XML reports under a Maven tree: per module and per test class, plus skipped test names."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(sys.argv[1])
label = sys.argv[2]
modules = {}
skipped = []
classes = {}
for report in sorted(root.glob("**/target/surefire-reports/TEST-*.xml")):
    module = str(report.parent.parent.parent.relative_to(root))
    suite = ET.parse(report).getroot()
    counts = modules.setdefault(module, {"tests": 0, "failures": 0, "errors": 0, "skipped": 0})
    for key in counts:
        counts[key] += int(suite.get(key, 0))
    classes[suite.get("name")] = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    for case in suite.iter("testcase"):
        if case.find("skipped") is not None:
            skipped.append(f"{case.get('classname')}#{case.get('name')}")
total = {k: sum(m[k] for m in modules.values()) for k in ("tests", "failures", "errors", "skipped")}
print(json.dumps({"label": label, "total": total, "modules": modules, "skipped": skipped, "classes": classes},
                 indent=1, sort_keys=True))
