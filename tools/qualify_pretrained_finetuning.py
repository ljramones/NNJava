#!/usr/bin/env python3
"""Qualify real pretrained LoRA through an independent JPMS application, with isolated timing/diagnostics."""
from benchmark_support import DYNAMISGPU_VERSION, lock_for_variants, portable_evidence_on_exit
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess

from benchmark_inference import ROOT, NNJAVA_VERSION, KERNELS_VERSION, distribution

VARIANTS = {"cpu-scalar": ("vectrix", False), "cpu-simd": ("vectrix", True),
            "metal-exact": ("vectrix-gpu-exact", False), "metal-throughput": ("dynamis-gpu-throughput", False)}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_interpreter(path):
    # Resolving a venv's symlink selects its base interpreter and loses the environment.
    return str(Path(path).absolute())


CONSUMER_CLASSES = Path("examples/finetuning-consumer/target/classes")


def snapshot_baseline(summary_path, output):
    previous = json.loads(summary_path.read_text())
    if previous["accepted"] is not True or previous["source_dirty"] is not False:
        raise ValueError("Baseline requires an accepted clean-source run")
    sources = {Path(name): output / Path(name).name for name in previous["artifact_sha256"]}
    if len(set(sources.values())) != len(sources):
        raise ValueError("Baseline artifact filenames collide")
    sources.update({ROOT / name: output / "classes" / Path(name).relative_to(CONSUMER_CLASSES)
                    for name in previous["consumer_class_sha256"]})
    expected = {Path(name): value for name, value in previous["artifact_sha256"].items()}
    expected.update({ROOT / name: value for name, value in previous["consumer_class_sha256"].items()})
    if any(digest(source) != expected[source] for source in sources):
        raise ValueError("Baseline artifacts/classes no longer match their recorded hashes")
    output.mkdir(parents=True)
    for source, target in sources.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(summary_path, output / "summary.json")


def load_baseline(directory, current, paths):
    previous = json.loads((directory / "summary.json").read_text())
    if previous["accepted"] is not True or previous["source_dirty"] is not False:
        raise ValueError("Baseline requires an accepted clean-source run")
    for field in ("consumer_class_sha256", "dataset_sha256", "manifest"):
        if previous[field] != current[field]:
            raise ValueError("Baseline cohort changed: " + field)
    hashes = {}
    by_name = {}
    for name, checksum in previous["artifact_sha256"].items():
        filename = Path(name).name
        if filename in by_name:
            raise ValueError("Baseline artifact filenames collide")
        by_name[filename] = directory / filename
        hashes[str(directory / filename)] = checksum
    for name, checksum in previous["consumer_class_sha256"].items():
        hashes[str(directory / "classes" / Path(name).relative_to(CONSUMER_CLASSES))] = checksum
    if any(digest(path) != checksum for path, checksum in hashes.items()):
        raise ValueError("Baseline artifact/class checksum mismatch")
    selected = {variant: [directory / "classes", *[by_name[path.name] for path in entries[1:]]] for variant, entries in paths.items()}
    return selected, previous, hashes


def validate_reuse_identity(previous, current, prepared, recipe):
    if previous["source_dirty"] is not False:
        raise ValueError("Reuse requires a clean recorded qualification source")
    for field in ("consumer_class_sha256", "dataset_sha256", "manifest"):
        if previous[field] != current[field]:
            raise ValueError("Qualification identity changed: " + field)
    if any(previous["artifact_sha256"].get(path) != value for path, value in current["artifact_sha256"].items()):
        raise ValueError("Qualification artifacts changed")
    if bool(prepared.get("selected_targets", False)) != bool(recipe.get("selected_targets", False)):
        raise ValueError("Qualification readout policy changed")
    if any(prepared.get(key, False if key == "selected_targets" else None) != value for key, value in recipe.items()):
        raise ValueError("Qualification recipe changed")


def reuse_qualification(source, output, variants, policies, metadata, recipe):
    source = source.resolve()
    if source == output.resolve() or source in output.resolve().parents or output.resolve() in source.parents:
        raise ValueError("Reuse source and output must be separate directories")
    previous = json.loads((source / "commands.json").read_text())
    prepared = json.loads((source / "prepare/prepared.json").read_text())
    validate_reuse_identity(previous, metadata, prepared, recipe)
    prepared_hash = digest(source / "prepare/prepared.json")
    if digest(source / "prepare/initial-adapter.nnj") != prepared["initial_adapter_sha256"]:
        raise ValueError("Prepared adapter changed")
    cases = [("cpu-scalar", 0, "reference", "reference")]
    cases += [(v, p, "verify", f"{v}-p{p}-verify") for v in variants for p in policies if (v, p) != ("cpu-scalar", 0)]
    qualification = {}
    for variant, policy, phase, name in cases:
        report = json.loads((source / name / "report.json").read_text())
        validate_report(report, variant, phase, policy, prepared_hash)
        if digest(source / name / "adapter.nnj") != report["qualification"]["adapter_sha256"]:
            raise ValueError("Qualified adapter changed")
        qualification[f"{variant}:{policy}"] = report
    for name in ["prepare", *[item[3] for item in cases]]:
        shutil.copytree(source / name, output / name)
        shutil.copyfile(source / (name + ".log"), output / (name + ".log"))
    reference = qualification["cpu-scalar:0"]
    for description in reference["qualification"]["independent_export"].values():
        if isinstance(description, dict) and "sha256" in description:
            if digest(output / "reference" / description["file"]) != description["sha256"]:
                raise ValueError("Independent reference payload changed")
    shutil.copyfile(source / "commands.json", output / "qualification-commands.json")
    metadata["reused_qualification"] = {"source_directory": str(source), "source_commit": previous["source_commit"], "source_dirty": previous["source_dirty"],
                                         "commands_sha256": digest(output / "qualification-commands.json"), "prepared_sha256": prepared_hash,
                                         "copied_file_sha256": {str(path.relative_to(output)): digest(path) for name in ["prepare", *[item[3] for item in cases]] for path in (output / name).rglob("*") if path.is_file()}}
    return qualification


def module_path(repository, variant, tokenizer_provider=None):
    """tokenizer_provider adds that optional provider's module; None keeps the built-in tokenizers only."""
    provider, simd = VARIANTS[variant]
    def artifact(name, version=NNJAVA_VERSION, classifier=""):
        suffix = f"-{classifier}" if classifier else ""
        return repository / "org/dynamisengine" / name / version / f"{name}-{version}{suffix}.jar"
    paths = [ROOT / "examples/finetuning-consumer/target/classes"]
    paths += [artifact(name) for name in ("nnjava-core", "nnjava-nn", "nnjava-transformer", "nnjava-io", "nnjava-data", "nnjava-training", "nnjava-formats", "nnjava-pretrained", "nnjava-tokenizers")]
    paths += [artifact("vectrix-core", "5.0.0", "simd" if simd else ""), artifact("dynamis-ml-kernels-cpu", KERNELS_VERSION)]
    import xml.etree.ElementTree as ET
    properties = ET.parse(ROOT / "nnjava-bom/pom.xml").getroot().find("{http://maven.apache.org/POM/4.0.0}properties")
    jackson = properties.findtext("{http://maven.apache.org/POM/4.0.0}jackson.version")
    paths.append(repository / f"com/fasterxml/jackson/core/jackson-core/{jackson}/jackson-core-{jackson}.jar")
    # nnjava-tokenizers encodes with BurrToken, so the BurrToken release is always on the path.
    paths.append(artifact("burrtoken", properties.findtext("{http://maven.apache.org/POM/4.0.0}burrtoken.version")))
    if tokenizer_provider == "burrtoken":
        paths.append(artifact("nnjava-tokenizers-burrtoken"))
    elif tokenizer_provider is not None:
        raise ValueError(f"No module graph is known for tokenizer provider {tokenizer_provider!r}")
    if provider == "vectrix":
        paths.append(artifact("nnjava-backend-vectrix"))
    else:
        paths += [artifact("nnjava-backend-gpu"), artifact("dynamis-ml-kernels-gpu", KERNELS_VERSION)]
        paths += [artifact(name, DYNAMISGPU_VERSION) for name in ("dynamis-gpu-api", "dynamis-gpu-kernels", "dynamis-gpu-metal")]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    return paths


def java_command(paths, variant, heap="8g"):
    provider, simd = VARIANTS[variant]
    command = ["java", "-Xms256m", f"-Xmx{heap}"]
    if simd:
        command += ["--add-modules", "jdk.incubator.vector"]
    if provider != "vectrix":
        command += ["--add-modules", "org.dynamisengine.gpu.metal", "--enable-native-access=org.dynamisengine.gpu.metal"]
    return command + ["--module-path", os.pathsep.join(map(str, paths)), "-m", "example.nnjava.finetuning/example.PretrainedFineTuningConsumer"]


def validate_report(report, variant, phase, policy, prepared_hash):
    provider, simd = VARIANTS[variant]
    if (report["schema"], report["accepted"], report["provider"], report["phase"], report["checkpoint_blocks"], report["simd"], report["prepared_sha256"]) != (1, True, provider, phase, policy, simd, prepared_hash):
        raise ValueError("Worker identity/configuration mismatch")
    if report["cpu_backend_present"] != (provider == "vectrix") or report["vectrix"] != "5.0.0" or report["dynamisgpu"] != (None if provider == "vectrix" else DYNAMISGPU_VERSION):
        raise ValueError("Unexpected numerical dependency graph")
    gate = report["correctness"]
    if (gate["passed"] is not True or not math.isfinite(gate["max_absolute_error"]) or gate["max_absolute_error"] < 0
            or phase != "reference" and gate["compared_values"] < 1 or provider != "dynamis-gpu-throughput" and gate["max_absolute_error"] != 0):
        raise ValueError("Training correctness gate rejected")
    if (not math.isfinite(gate["max_gradient_relative_l2"]) or not math.isfinite(gate["minimum_gradient_cosine"])
            or not 0 <= gate["max_gradient_relative_l2"] <= .003 or not .9999 <= gate["minimum_gradient_cosine"] <= 1):
        raise ValueError("Gradient accuracy gate rejected")
    if phase in ("reference", "verify"):
        result = report["qualification"]
        for key in ("frozen_base_unchanged", "frozen_gradients_absent", "byte_identical_resume", "adapter_reload", "merge_parity", "bit_exact_unmerge"):
            if result[key] is not True:
                raise ValueError("Incomplete qualification: " + key)
        if phase == "verify" and result["cross_provider_cpu_adapter_reload"] is not True:
            raise ValueError("CPU adapter portability was not checked")
        if result["training_after"]["loss"] >= result["training_before"]["loss"]:
            raise ValueError("Training fixture did not learn")
        for split in ("training_before", "training_after", "validation_before", "validation_after"):
            if (not math.isfinite(result[split]["loss"]) or not math.isfinite(result[split]["perplexity"]) or result[split]["supervised_tokens"] <= 0):
                raise ValueError("Invalid evaluation")
    else:
        if phase == "diagnostics":
            if report["samples"] or not report["diagnostics"] or report["diagnostics"]["observed_peak_tensor_bytes"] < report["diagnostics"]["baseline_tensor_bytes"]:
                raise ValueError("Invalid untimed diagnostics")
        else:
            if report["diagnostics"] is not None or len(report["samples"]) < 3:
                raise ValueError("Timing mixed with diagnostics or missing samples")
            for sample in report["samples"]:
                if sample["step_ns"] <= 0 or sample["supervised_tokens"] <= 0 or not math.isfinite(sample["loss"]) or not math.isclose(sample["supervised_tokens_per_second"], sample["supervised_tokens"] * 1e9 / sample["step_ns"], rel_tol=1e-12):
                    raise ValueError("Invalid timing sample")
                expected = report["configuration"].get("supervised_tokens_per_update")
                if expected is not None and sample["supervised_tokens"] != expected:
                    raise ValueError("Timing reports cumulative epoch targets instead of update targets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "tools/pretrained/smollm2-135m.json")
    parser.add_argument("--data", type=Path, default=ROOT / "tools/pretrained/finetuning-fixture.json")
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--policies", default="0,2")
    parser.add_argument("--forks", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--sequence", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--learning-rate", type=float, default=.003)
    parser.add_argument("--worker-timeout-seconds", type=int, default=1800)
    parser.add_argument("--reference-python", type=Path, help="Optional existing environment matching pinned reference requirements; runs the independent PyTorch check")
    parser.add_argument("--reuse-qualification", type=Path, help="Copy accepted Java qualification into a new empty output after verifying artifacts, classes, data, recipe and payload hashes")
    parser.add_argument("--qualification-only", action="store_true", help="Run the correctness workflow without timing/diagnostic workers")
    parser.add_argument("--selected-targets", action="store_true", help="Use compact labels and selected-position vocabulary readout as a separate cohort")
    parser.add_argument("--baseline-artifacts", type=Path, help="Verified snapshot of an accepted baseline; alternate original/candidate timing JVMs and run separate diagnostics for both")
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    with lock_for_variants(args.variants.split(",")):
        return measure(args, parser)


def measure(args, parser):
    variants = args.variants.split(","); policies = [int(x) for x in args.policies.split(",")]
    if (not variants or len(set(variants)) != len(variants) or any(v not in VARIANTS for v in variants) or not policies or len(set(policies)) != len(policies)
            or min(policies) < 0 or args.forks < 1 or args.warmups < 1 or args.iterations < 3 or args.steps < max(2, args.warmups + args.iterations)
            or args.worker_timeout_seconds < 1 or not 2 <= args.sequence <= 256 or not 1 <= args.rank <= 64 or not 0 <= args.dropout < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Choose unique known variants/policies and bounded positive run dimensions")
    manifest = json.loads(args.manifest.read_text())
    for name, expected in manifest["files"].items():
        if digest(args.model_dir / name) != expected:
            raise ValueError("Checkpoint asset differs from manifest: " + name)
    paths = {v: module_path(args.repository, v) for v in set(variants) | {"cpu-scalar"}}
    artifacts = {str(path): digest(path) for entries in paths.values() for path in entries if path.is_file()}
    consumer_classes = {str(path.relative_to(ROOT)): digest(path) for path in (ROOT / "examples/finetuning-consumer/target/classes").rglob("*.class")}
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Output must be empty; existing evidence is never overwritten")
    metadata = {"schema": 1, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)), "platform": platform.platform(),
                "artifact_sha256": artifacts, "consumer_class_sha256": consumer_classes, "dataset_sha256": digest(args.data), "manifest": manifest, "order": []}
    baseline_paths = baseline_previous = baseline_hashes = None
    if args.baseline_artifacts:
        baseline_paths, baseline_previous, baseline_hashes = load_baseline(args.baseline_artifacts.resolve(), metadata, paths)
        shutil.copyfile(args.baseline_artifacts / "summary.json", args.output / "baseline-summary.json")
        metadata["baseline"] = {"source_commit": baseline_previous["source_commit"], "source_dirty": baseline_previous["source_dirty"],
                                "original_qualification": baseline_previous.get("reused_qualification"),
                                "summary_sha256": digest(args.output / "baseline-summary.json"), "archived_artifact_class_sha256": baseline_hashes,
                                "timing_order": "fork 0 baseline/candidate; fork 1 candidate/baseline, repeating parity"}
    def worker(variant, phase, policy, name, extra=(), implementation="candidate"):
        out = args.output / name
        selected_paths = baseline_paths if implementation == "baseline" else paths
        command = java_command(selected_paths[variant], variant) + ["--phase", phase, "--model-dir", str(args.model_dir.resolve()), "--output", str(out.resolve())]
        if phase == "prepare":
            for key, value in (("manifest", args.manifest.resolve()), ("data", args.data.resolve()), ("sequence", args.sequence), ("steps", args.steps), ("rank", args.rank), ("dropout", args.dropout), ("learning-rate", args.learning_rate)):
                command += ["--" + key, str(value)]
            if args.selected_targets:
                command += ["--selected-targets", "true"]
        else:
            command += ["--prepared", str((args.output / "prepare/prepared.json").resolve()), "--provider", VARIANTS[variant][0], "--checkpoint-blocks", str(policy)]
            if phase != "reference":
                command += ["--reference", str((args.output / "reference").resolve())]
            if phase in ("timing", "diagnostics"):
                command += ["--warmups", str(args.warmups), "--iterations", str(args.iterations)]
        command += list(extra)
        metadata["order"].append({"variant": variant, "phase": phase, "policy": policy, "implementation": implementation,
                                  "command": command, "output": name, "load_before": os.getloadavg()})
        (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Starting {name}", flush=True)
        with (args.output / (name + ".log")).open("w") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=args.worker_timeout_seconds)
        metadata["order"][-1]["load_after"] = os.getloadavg()
        if phase == "prepare":
            return
        report = json.loads((out / "report.json").read_text())
        validate_report(report, variant, phase, policy, digest(args.output / "prepare/prepared.json"))
        return report
    if args.reuse_qualification:
        f32 = lambda value: struct.unpack("f", struct.pack("f", value))[0]
        recipe = {"sequence": args.sequence, "steps": args.steps, "rank": args.rank, "alpha": 2 * args.rank, "accumulation": 2, "seed": 42,
                  "dropout": f32(args.dropout), "learning_rate": f32(args.learning_rate), "selected_targets": args.selected_targets}
        qualification = reuse_qualification(args.reuse_qualification, args.output, variants, policies, metadata, recipe)
        print("Reused accepted Java qualification with identical artifacts/classes/data/recipe", flush=True)
    else:
        worker("cpu-scalar", "prepare", 0, "prepare")
        reference = worker("cpu-scalar", "reference", 0, "reference")
        qualification = {"cpu-scalar:0": reference}
        for variant in variants:
            for policy in policies:
                if (variant, policy) == ("cpu-scalar", 0):
                    continue
                qualification[f"{variant}:{policy}"] = worker(variant, "verify", policy, f"{variant}-p{policy}-verify")
    exact_hashes = {}
    for report in qualification.values():
        if report["provider"] != "dynamis-gpu-throughput":
            exact_hashes.setdefault(str(report["checkpoint_blocks"]), set()).add(report["qualification"]["final_checkpoint_sha256"])
    if any(len(hashes) != 1 for hashes in exact_hashes.values()):
        raise ValueError("Exact CPU/Metal checkpoints differ for the same execution policy")
    if baseline_previous:
        if baseline_previous["prepared_sha256"] != digest(args.output / "prepare/prepared.json"):
            raise ValueError("Baseline prepared recipe/initialization differs")
        for key, report in qualification.items():
            if report["qualification"]["final_checkpoint_sha256"] != baseline_previous["qualification"][key]["qualification"]["final_checkpoint_sha256"]:
                raise ValueError("Baseline/candidate final checkpoint differs: " + key)
        metadata["baseline"]["all_provider_policy_checkpoints_identical"] = True
    independent = None
    if args.reference_python:
        script = ROOT / "tools/pretrained/generate_finetuning_reference.py"
        command = [reference_interpreter(args.reference_python), str(script), "--model-dir", str(args.model_dir.resolve()),
                   "--prepared", str((args.output / "prepare/prepared.json").resolve()), "--reference-dir", str((args.output / "reference").resolve()),
                   "--output", str((args.output / "independent-pytorch.json").resolve())]
        metadata["order"].append({"phase": "independent-pytorch", "command": command, "program_sha256": digest(script)})
        (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print("Starting independent PyTorch logits/gradient check", flush=True)
        with (args.output / "independent-pytorch.log").open("w") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=args.worker_timeout_seconds)
        independent = json.loads((args.output / "independent-pytorch.json").read_text())
        if independent["passed"] is not True or independent["prepared_sha256"] != digest(args.output / "prepare/prepared.json"):
            raise ValueError("Independent reference failed or used another cohort")
    timing = {}; diagnostics = {}
    if not args.qualification_only:
        cohorts = [(variant, policy) for variant in variants for policy in policies]
        for fork in range(args.forks):
            for variant, policy in cohorts[fork % len(cohorts):] + cohorts[:fork % len(cohorts)]:
                implementations = (["baseline", "candidate"] if fork % 2 == 0 else ["candidate", "baseline"]) if baseline_paths else ["candidate"]
                for implementation in implementations:
                    prefix = "baseline-" if implementation == "baseline" else ""
                    key = f"{prefix}{variant}:p{policy}"
                    timing.setdefault(key, []).append(worker(variant, "timing", policy, f"{prefix}{variant}-p{policy}-timing-{fork}", implementation=implementation))
        for index, (variant, policy) in enumerate(cohorts):
            implementations = (["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]) if baseline_paths else ["candidate"]
            for implementation in implementations:
                prefix = "baseline-" if implementation == "baseline" else ""
                diagnostics[f"{prefix}{variant}:p{policy}"] = worker(variant, "diagnostics", policy, f"{prefix}{variant}-p{policy}-diagnostics", implementation=implementation)
    if any(digest(path) != checksum for path, checksum in artifacts.items()) or any(digest(ROOT / path) != checksum for path, checksum in consumer_classes.items()):
        raise ValueError("Artifacts changed during qualification")
    if baseline_hashes and any(digest(path) != checksum for path, checksum in baseline_hashes.items()):
        raise ValueError("Baseline artifacts changed during qualification")
    results = []
    for cohort, runs in timing.items():
        samples = [sample for run in runs for sample in run["samples"]]
        results.append({"cohort": cohort, "forks": len(runs), "samples": len(samples), "step_ms": distribution([s["step_ns"] / 1e6 for s in samples]),
                        "supervised_tokens_per_second": distribution([s["supervised_tokens_per_second"] for s in samples]), "diagnostics": diagnostics[cohort]["diagnostics"]})
    summary = {**metadata, "accepted": True, "prepared_sha256": digest(args.output / "prepare/prepared.json"), "qualification": qualification, "results": results,
               "exact_checkpoint_sha256_by_policy": {policy: next(iter(hashes)) for policy, hashes in exact_hashes.items()},
               "independent_reference": independent,
               "scope": "Real pretrained weights, original tiny response-only fixture; bounded pipeline qualification and measured tradeoffs, not general model quality or large-corpus training."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for result in results:
        print(result["cohort"], "median step ms", result["step_ms"]["median"], "observed tensor peak", result["diagnostics"]["observed_peak_tensor_bytes"])


if __name__ == "__main__":
    main()
