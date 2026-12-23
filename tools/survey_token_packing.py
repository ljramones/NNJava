#!/usr/bin/env python3
"""Measure padding and supervised context identities before changing token packing."""
import argparse
import json
from pathlib import Path
import subprocess

from qualify_pretrained_finetuning import ROOT, digest, java_command, module_path

from benchmark_support import portable_evidence_on_exit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "tools/pretrained/data-efficiency-fixture.json")
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--tokenizer-provider", choices=["burrtoken"], help="Optional tokenizer provider; omit for the original NNJava tokenizer")
    parser.add_argument("--tokenizer-profile", help="The provider's explicit profile, e.g. smollm2-135m; required with --tokenizer-provider")
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    if not 1 <= args.sequence <= 256:
        parser.error("Sequence length must be 1..256")
    if (args.tokenizer_provider is None) != (args.tokenizer_profile is None):
        parser.error("--tokenizer-provider and --tokenizer-profile go together")
    manifest = json.loads((ROOT / "tools/pretrained/smollm2-135m.json").read_text())
    if digest(args.model_dir / "tokenizer.json") != manifest["files"]["tokenizer.json"]:
        raise ValueError("Tokenizer differs from pinned assets")
    paths = module_path(args.repository, "cpu-scalar", args.tokenizer_provider)
    hashes = {str(p): digest(p) for p in paths if p.is_file()}
    classes = {str(p.relative_to(ROOT)): digest(p) for p in paths[0].rglob("*.class")}
    args.output.mkdir(parents=True)
    command = java_command(paths, "cpu-scalar")
    command[-1] = "example.nnjava.finetuning/example.PackingSurveyConsumer"
    command += ["--model-dir", str(args.model_dir.resolve()), "--data", str(args.data.resolve()),
                "--output", str((args.output / "prepared.json").resolve()), "--sequence", str(args.sequence)]
    if args.tokenizer_provider:
        command += ["--tokenizer-provider", args.tokenizer_provider, "--tokenizer-profile", args.tokenizer_profile]
    metadata = {"schema": 1, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
                "artifact_sha256": hashes, "consumer_class_sha256": classes, "command": command}
    with (args.output / "survey.log").open("w") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if any(digest(p) != value for p, value in hashes.items()) or any(digest(ROOT / p) != value for p, value in classes.items()):
        raise ValueError("Survey artifacts changed")
    metadata["prepared_sha256"] = digest(args.output / "prepared.json")
    (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(json.loads((args.output / "prepared.json").read_text())["existing_packing_survey"], indent=2))


if __name__ == "__main__":
    main()
