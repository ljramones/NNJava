"""Reconcile a checkpoint's surefire summaries with baseline A: identical per class except new adapter classes."""
import json, sys
W, label = sys.argv[1], sys.argv[2]
report = {}
for run in ("scalar", "simd-gpu", "metal"):
    a = json.load(open(f"{W}/evidence/A-{run}-tests.json")); x = json.load(open(f"{W}/evidence/{label}-{run}-tests.json"))
    changed = {c: (a["classes"].get(c), x["classes"].get(c)) for c in set(a["classes"]) | set(x["classes"]) if a["classes"].get(c) != x["classes"].get(c)}
    unexpected = {c: v for c, v in changed.items() if not (v[0] is None and ".burrtoken." in c)}
    report[run] = {"A_total": a["total"], f"{label}_total": x["total"], "new_classes": sorted(c for c, v in changed.items() if v[0] is None),
                   "unexpected_differences": unexpected, "skipped_identical": a["skipped"] == x["skipped"]}
print(json.dumps(report, indent=1))
