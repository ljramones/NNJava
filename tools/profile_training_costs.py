#!/usr/bin/env python3
"""Profile synchronized readout attribution and separate pretrained checkpoint IO stages."""
import argparse
from benchmark_support import DYNAMISGPU_VERSION
import json
import math
from pathlib import Path
import statistics
import subprocess

from benchmark_support import lock_for_variants, portable_evidence_on_exit
from qualify_pretrained_finetuning import ROOT, VARIANTS, digest, java_command, load_baseline, module_path

STAGES = ("model_capture", "optimizer_capture", "archive_write", "archive_read", "state_apply", "trainer_restore", "adapter_save", "trainer_save")


def validate_report(report, variant, phase, policy, prepared_hash, seed_hash):
    provider, simd = VARIANTS[variant]
    if (report["schema"], report["accepted"], report["provider"], report["phase"], report["checkpoint_blocks"],
            report["prepared_sha256"], report["simd"]) != (1, True, provider, phase, policy, prepared_hash, simd):
        raise ValueError("Profile identity differs")
    if (report["cpu_backend_present"] != (provider == "vectrix") or report["vectrix"] != "5.0.0"
            or report["dynamisgpu"] != (None if provider == "vectrix" else DYNAMISGPU_VERSION)
            or provider != "vectrix" and "METAL:" not in report["device"]):
        raise ValueError("Wrong numerical/device graph")
    gate = report["correctness"]
    if (gate["passed"] is not True or not math.isfinite(gate["max_absolute_error"]) or gate["max_absolute_error"] < 0
            or provider != "dynamis-gpu-throughput" and gate["max_absolute_error"] != 0
            or not math.isfinite(gate["max_gradient_relative_l2"]) or not 0 <= gate["max_gradient_relative_l2"] <= .003
            or not math.isfinite(gate["minimum_gradient_cosine"]) or not .9999 <= gate["minimum_gradient_cosine"] <= 1):
        raise ValueError("Profile numerical gate rejected")
    if phase == "readout":
        if gate["compared_values"] <= 0 or report["diagnostics_only"] is not True or len(report["samples"]) != 1:
            raise ValueError("Missing readout correctness or diagnostic attribution")
        sample = report["samples"][0]; profile = sample["attribution"]
        if (sample["step"] != 4 or sample["supervised_tokens"] != 4 or not math.isfinite(sample["loss"])
                or type(sample["synchronized_wall_ns"]) is not int or sample["synchronized_wall_ns"] <= 0 or profile["serialized"] is not True):
            raise ValueError("Invalid synchronized diagnostic sample")
        for name in ("readout_forward", "readout_input_backward", "cross_entropy_forward", "cross_entropy_backward"):
            if profile["counts"].get(name) != 2 or profile["operation_ns"].get(name, 0) <= 0:
                raise ValueError("Missing expected two-microbatch readout bucket: " + name)
        if (any(type(n) is not int or n < 0 for n in profile["operation_ns"].values())
                or any(type(n) is not int or n < 0 for n in profile["counts"].values())
                or sum(profile["operation_ns"].values()) > sample["synchronized_wall_ns"]):
            raise ValueError("Invalid attribution sum")
    elif phase == "io-prepare":
        if report["seed_sha256"] != seed_hash or report["seed_bytes"] <= 0 or gate["compared_values"] <= 0:
            raise ValueError("IO seed differs from original pretrained checkpoint")
    elif phase == "io":
        if report["seed_sha256"] != seed_hash or report["byte_identical_roundtrips"] is not True or report["checkpoint_bytes"] <= 0 or len(report["samples"]) != 3:
            raise ValueError("Incomplete byte-identical IO experiment")
        for index, sample in enumerate(report["samples"]):
            if sample["iteration"] != index or set(sample["stages"]) != set(STAGES):
                raise ValueError("Missing IO stage")
            for stage in sample["stages"].values():
                if (type(stage["elapsed_ns"]) is not int or stage["elapsed_ns"] <= 0 or type(stage["gc_millis"]) is not int
                        or stage["gc_millis"] < 0 or stage["transfers"]["serialized"] is not False):
                    raise ValueError("IO timing contains serialized operation instrumentation")
    else:
        raise ValueError("Unknown phase")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--mode", choices=("all", "readout", "io"), default="all")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--forks", type=int, default=2)
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--baseline-artifacts", type=Path)
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    with lock_for_variants(args.variants.split(",")):
        return measure(args, parser)


def measure(args, parser):
    variants = args.variants.split(",")
    if (len(set(variants)) != len(variants) or not variants or set(variants) - VARIANTS.keys()
            or variants[0] != "cpu-scalar" or args.forks < 2 or args.baseline_artifacts and args.mode != "io"):
        parser.error("Use unique known variants with scalar CPU first, at least two forks, and IO-only baseline comparison")
    qualification = json.loads((args.qualification_dir / "summary.json").read_text())
    if qualification["accepted"] is not True or qualification["source_dirty"] is not False or len(qualification["qualification"]) != 8:
        raise ValueError("Need accepted clean-source eight-case pretrained qualification")
    prepared_path = (args.qualification_dir / "prepare/prepared.json").resolve()
    prepared_hash = digest(prepared_path)
    if prepared_hash != qualification["prepared_sha256"]:
        raise ValueError("Qualified preparation changed")
    seed_hash = qualification["qualification"]["cpu-scalar:0"]["qualification"]["final_checkpoint_sha256"]
    reference = (args.qualification_dir / "reference").resolve()
    for name in ("report.json", "step-1.nnjr", "step-8.nnjr"):
        if not (reference / name).is_file():
            raise FileNotFoundError(reference / name)
    oracle_hashes = {str(p): digest(p) for p in (prepared_path, prepared_path.with_name("initial-adapter.nnj"),
                     reference / "report.json", reference / "step-1.nnjr", reference / "step-8.nnjr")}
    paths = {v: module_path(args.repository, v) for v in variants}
    metadata = {"schema": 1, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
                "artifact_sha256": {str(p): digest(p) for entries in paths.values() for p in entries if p.is_file()},
                "consumer_class_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths["cpu-scalar"][0].rglob("*.class")},
                "prepared_sha256": prepared_hash, "oracle_sha256": oracle_hashes, "qualification_source_commit": qualification["source_commit"],
                "manifest": qualification["manifest"], "dataset_sha256": qualification["dataset_sha256"], "commands": []}
    metadata["program_sha256"] = {str(p): digest(p) for p in (ROOT / "tools/profile_training_costs.py", ROOT / "tools/qualify_pretrained_finetuning.py")}
    args.output = args.output.resolve(); args.output.mkdir(parents=True)
    baseline_paths, baseline_hashes = None, {}
    if args.baseline_artifacts:
        baseline_paths, previous, baseline_hashes = load_baseline(args.baseline_artifacts.resolve(), metadata, paths)
        if previous["prepared_sha256"] != prepared_hash:
            raise ValueError("Baseline IO cohort changed")
        metadata["baseline"] = {"source_commit": previous["source_commit"], "artifact_class_sha256": baseline_hashes}
    def worker(variant, policy, phase, name, implementation="candidate"):
        selected = baseline_paths if implementation == "baseline" else paths
        command = java_command(selected[variant], variant)
        command[-1] = "example.nnjava.finetuning/example.TrainingCostConsumer"
        command += ["--phase", phase, "--model-dir", str(args.model_dir.resolve()), "--prepared", str(prepared_path),
                    "--reference", str(reference), "--provider", VARIANTS[variant][0], "--checkpoint-blocks", str(policy), "--output", str(args.output / name)]
        if args.seed: command += ["--seed", str(args.seed.resolve())]
        metadata["commands"].append(command)
        (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print("Starting " + name, flush=True)
        with (args.output / (name + ".log")).open("x") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)
        report = json.loads((args.output / name / "report.json").read_text())
        validate_report(report, variant, phase, policy, prepared_hash, seed_hash)
        return report
    readout, io = {}, {}
    if args.mode != "io":
        cases = [(v, p) for v in variants for p in (0, 2)]
        for fork in range(args.forks):
            for variant, policy in (cases if fork % 2 == 0 else cases[::-1]):
                readout.setdefault(f"{variant}:{policy}", []).append(worker(variant, policy, "readout", f"{variant}-p{policy}-readout-{fork}"))
    if args.mode != "readout":
        if not args.seed:
            worker("cpu-scalar", 0, "io-prepare", "seed")
            args.seed = args.output / "seed/seed.nnj"
        if digest(args.seed) != seed_hash:
            raise ValueError("IO source checkpoint differs from original CPU golden checkpoint")
        io_variants = [v for v in variants if v != "cpu-simd"]
        for fork in range(args.forks):
            for variant in (io_variants if fork % 2 == 0 else io_variants[::-1]):
                implementations = (["baseline", "candidate"] if fork % 2 == 0 else ["candidate", "baseline"]) if baseline_paths else ["candidate"]
                for implementation in implementations:
                    key = f"{implementation}:{variant}"
                    io.setdefault(key, []).append(worker(variant, 0, "io", f"{implementation}-{variant}-io-{fork}", implementation))
        if digest(args.seed) != seed_hash: raise ValueError("IO seed changed")
    for mapping in (metadata["artifact_sha256"], {str(ROOT / p): h for p, h in metadata["consumer_class_sha256"].items()}, oracle_hashes, baseline_hashes, metadata["program_sha256"]):
        if any(digest(Path(p)) != h for p, h in mapping.items()): raise ValueError("Profile artifacts/oracle changed")
    summary = dict(metadata, accepted=True, readout=readout, io=io, seed_sha256=seed_hash,
                   seed_path=None if args.seed is None else str(args.seed.resolve()),
                   io_median_ms={key: {stage: statistics.median(sample["stages"][stage]["elapsed_ns"] for run in runs for sample in run["samples"]) / 1e6 for stage in STAGES} for key, runs in io.items()},
                   scope="Serialized backend attribution is diagnostic, not ordinary step-time attribution. IO stages are separate overlapping experiments, warm-cache buffered IO, no fsync guarantee. Original model/recipe/numerical gates retained.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accepted": True, "readout_cases": len(readout), "io_cases": len(io)}))


if __name__ == "__main__":
    main()
