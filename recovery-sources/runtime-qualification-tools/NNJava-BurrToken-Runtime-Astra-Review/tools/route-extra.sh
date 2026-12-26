#!/usr/bin/env bash
set -uo pipefail
W=<workspace>
MODEL=$HOME/.cache/expresso-bench/nnjava-reference/smollm2-135m; R=$W/evidence/route
rm -rf "$R/B-burrtoken-repeat" "$R/B-neg-unknown"
python3 -I "$W/tools/route.py" "$W/nnjava" "$W/m2-work" "$MODEL" "$R/B-burrtoken-repeat" --tokenizer-provider burrtoken --tokenizer-profile smollm2-135m > "$R/B-burrtoken-repeat.log" 2>&1; echo "repeat exit $?"
mkdir -p "$R/B-neg-unknown"
cd "$W/nnjava" && python3 - "$W" "$MODEL" "$R/B-neg-unknown" <<'PY'
import subprocess, sys
from pathlib import Path
W, model, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(W / "nnjava/tools"))
from qualify_pretrained_finetuning import java_command, module_path
command = java_command(module_path(W / "m2-work", "cpu-scalar", "burrtoken"), "cpu-scalar")
command[-1] = "example.nnjava.finetuning/example.PackingSurveyConsumer"
for provider in ("sentencepiece", "utf8-bytes"):
    run = subprocess.run(command + ["--model-dir", model, "--data", str(W / "nnjava/tools/pretrained/data-efficiency-fixture.json"),
                                    "--output", str(out / f"{provider}.json"), "--tokenizer-provider", provider, "--tokenizer-profile", "smollm2-135m"],
                         capture_output=True, text=True)
    print(provider, "exit", run.returncode, "|", next(l for l in run.stderr.splitlines() if "Exception" in l))
PY
