#!/usr/bin/env bash
# Branch: install, build the examples, run the legacy and BurrToken routes and the refusal cases.
set -uo pipefail
W=<workspace>
T=$W/${1:-nnjava}; L=${2:-B}
M=(-B -s "$W/tools/settings.xml" "-Dmaven.repo.local=$W/m2-work")
MODEL=$HOME/.cache/expresso-bench/nnjava-reference/smollm2-135m
R=$W/evidence/route
mvn "${M[@]}" -f "$T/pom.xml" -DskipTests clean install > "$W/evidence/$L-route-install.log" 2>&1 || { echo install failed; exit 1; }
mvn "${M[@]}" -f "$T/examples/pom.xml" -DskipTests clean verify > "$W/evidence/$L-route-examples.log" 2>&1 || { echo examples failed; exit 1; }
rm -rf "$R/$L-"*; mkdir -p "$R"
python3 -I "$W/tools/route.py" "$T" "$W/m2-work" "$MODEL" "$R/$L-legacy" > "$R/$L-legacy.log" 2>&1; echo "legacy exit $?"
python3 -I "$W/tools/route.py" "$T" "$W/m2-work" "$MODEL" "$R/$L-burrtoken" --tokenizer-provider burrtoken --tokenizer-profile smollm2-135m > "$R/$L-burrtoken.log" 2>&1; echo "burrtoken exit $?"
# Refusals: provider without profile, family name instead of the profile, edited IDs in a prepared survey.
python3 -I "$W/tools/route.py" "$T" "$W/m2-work" "$MODEL" "$R/$L-neg-noprofile" --tokenizer-provider burrtoken > "$R/$L-neg-noprofile.log" 2>&1; echo "no-profile exit $?"
python3 -I "$W/tools/route.py" "$T" "$W/m2-work" "$MODEL" "$R/$L-neg-family" --tokenizer-provider burrtoken --tokenizer-profile smollm > "$R/$L-neg-family.log" 2>&1; echo "family-name exit $?"
mkdir -p "$R/$L-neg-tampered"
python3 -I - "$R/$L-burrtoken/survey/prepared.json" "$R/$L-neg-tampered/prepared.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
row = d["data"]["train"][0]
row["response_ids"][0] = (row["response_ids"][0] + 1) % len(d["dense_to_source_token_ids"])
json.dump(d, open(sys.argv[2], "w"), indent=2)
PY
python3 -I "$W/tools/route.py" "$T" "$W/m2-work" "$MODEL" "$R/$L-neg-tampered" --tokenizer-provider burrtoken --prepare-only "$R/$L-neg-tampered/prepared.json" > "$R/$L-neg-tampered.log" 2>&1; echo "tampered exit $?"
mkdir -p "$R/$L-neg-stalefile"
python3 -I - "$R/$L-burrtoken/survey/prepared.json" "$R/$L-neg-stalefile/prepared.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["tokenizer_sha256"] = "0" * 64
json.dump(d, open(sys.argv[2], "w"), indent=2)
PY
python3 -I "$W/tools/route.py" "$T" "$W/m2-work" "$MODEL" "$R/$L-neg-stalefile" --tokenizer-provider burrtoken --prepare-only "$R/$L-neg-stalefile/prepared.json" > "$R/$L-neg-stalefile.log" 2>&1; echo "stale-file exit $?"
