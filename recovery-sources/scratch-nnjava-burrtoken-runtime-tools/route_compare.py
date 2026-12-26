"""Compare route outputs: byte identity where expected, and identity apart from the additive tokenizer record."""
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1]); out = {}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def files(d): return {p.relative_to(d).as_posix(): sha(p) for p in sorted(d.rglob("*")) if p.is_file()}
label = sys.argv[2] if len(sys.argv) > 2 else "B"
a, b, c = root / "A-legacy", root / f"{label}-legacy", root / f"{label}-burrtoken"
for name in ("survey/prepared.json",):
    out[f"A_vs_{label}_legacy_" + name] = (a / name).read_bytes() == (b / name).read_bytes()
fa, fb, fc = files(a / "data-efficiency"), files(b / "data-efficiency"), files(c / "data-efficiency")
out[f"A_vs_{label}_legacy_data_efficiency_all_files_identical"] = fa == fb
out["data_efficiency_files"] = len(fa)
same = {k for k in fb if fb[k] == fc.get(k)}
out["legacy_vs_burrtoken_data_efficiency_identical_files"] = sorted(same) == sorted(k for k in fb if k != "prepared.json")
out["legacy_vs_burrtoken_differing_files"] = sorted(set(fb) ^ set(fc) | {k for k in fb if fb[k] != fc.get(k)})
s_legacy = json.loads((b / "survey/prepared.json").read_text()); s_burr = json.loads((c / "survey/prepared.json").read_text())
record = s_burr["data"].pop("tokenizer")
out["survey_identical_without_tokenizer_record"] = s_legacy == s_burr
p_legacy = json.loads((b / "data-efficiency/prepared.json").read_text()); p_burr = json.loads((c / "data-efficiency/prepared.json").read_text())
p_burr["data"].pop("tokenizer"); diff = sorted(k for k in set(p_legacy) | set(p_burr) if p_legacy.get(k) != p_burr.get(k))
out["data_efficiency_prepared_differs_only_in"] = diff
out["tokenizer_record"] = record
out["legacy_survey_prepared_sha256"] = sha(b / "survey/prepared.json")
out["burrtoken_survey_prepared_sha256"] = sha(c / "survey/prepared.json")
print(json.dumps(out, indent=1))
