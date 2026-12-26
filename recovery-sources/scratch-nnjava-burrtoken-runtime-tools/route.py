"""Run the fine-tuning example's data route in one tree: packing survey, then data-efficiency preparation.

usage: route.py TREE REPOSITORY MODEL_DIR OUTPUT [--tokenizer-provider ID --tokenizer-profile P] [--prepare-only SURVEY_JSON]
"""
import subprocess
import sys
from pathlib import Path

tree, repository, model, output = (Path(a) for a in sys.argv[1:5])
rest = sys.argv[5:]
sys.path.insert(0, str(tree / "tools"))
from qualify_pretrained_finetuning import java_command, module_path  # noqa: E402

provider = rest[rest.index("--tokenizer-provider") + 1] if "--tokenizer-provider" in rest else None
if "--prepare-only" in rest:
    survey = Path(rest[rest.index("--prepare-only") + 1])
else:
    survey = output / "survey" / "prepared.json"
    subprocess.run([sys.executable, str(tree / "tools/survey_token_packing.py"), "--model-dir", str(model),
                    "--output", str(output / "survey"), "--repository", str(repository), *rest], cwd=tree, check=True)
graph = module_path(repository, "cpu-scalar", provider) if provider else module_path(repository, "cpu-scalar")
command = java_command(graph, "cpu-scalar")
command[-1] = "example.nnjava.finetuning/example.DataEfficiencyConsumer"
command += ["--phase", "prepare", "--survey", str(survey.resolve()), "--output", str((output / "data-efficiency").resolve())]
sys.exit(subprocess.run(command, cwd=tree).returncode)
