#!/usr/bin/env python3
"""Qualify context-preserving sequence batching, then measure equal-corpus updates."""
from benchmark_support import DYNAMISGPU_VERSION, lock_for_variants, portable_evidence_on_exit
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess

from qualify_pretrained_finetuning import ROOT, VARIANTS, digest, java_command, module_path, reference_interpreter

COHORTS = ("unpacked-fixed", "packed-preserve", "unpacked-budget")
WORK = ("supervised_targets", "materialized_input_slots", "real_input_pairs", "processed_input_slots",
        "processed_real_pairs", "microbatches", "epoch")


def validate_sample(sample, expected=None):
    if any(type(sample[key]) is not int or sample[key] <= 0 for key in WORK):
        raise ValueError("Invalid epoch work counts")
    if (sample["real_input_pairs"] > sample["materialized_input_slots"]
            or sample["processed_real_pairs"] > sample["processed_input_slots"]
            or sample["processed_input_slots"] > sample["materialized_input_slots"]
            or not math.isfinite(sample["loss"])):
        raise ValueError("Invalid padding/work/loss")
    if expected is not None and any(sample[key] != expected[key] for key in WORK):
        raise ValueError("Epoch work differs from qualified CPU cohort")
    if "step_ns" in sample:
        if (sample["step_ns"] <= 0 or not math.isclose(sample["supervised_targets_per_second"],
                sample["supervised_targets"] * 1e9 / sample["step_ns"], rel_tol=1e-12)):
            raise ValueError("Invalid update target rate")


def validate_report(report, variant, phase, policy, cohort, prepared_hash, targets, reference=None):
    provider, simd = VARIANTS[variant]
    if (report["schema"], report["accepted"], report["provider"], report["phase"], report["checkpoint_blocks"],
            report["simd"], report["prepared_sha256"], report["cohort"]) != (1, True, provider, phase, policy, simd, prepared_hash, cohort):
        raise ValueError("Worker identity differs")
    if (report["cpu_backend_present"] != (provider == "vectrix") or report["vectrix"] != "5.0.0"
            or report["dynamisgpu"] != (None if provider == "vectrix" else DYNAMISGPU_VERSION)
            or provider != "vectrix" and "METAL" not in report["device"]):
        raise ValueError("Numerical dependency/device graph differs")
    gate = report["correctness"]
    if (gate["passed"] is not True or phase != "reference" and gate["compared_values"] < 1
            or not math.isfinite(gate["max_absolute_error"]) or gate["max_absolute_error"] < 0
            or provider != "dynamis-gpu-throughput" and gate["max_absolute_error"] != 0
            or not math.isfinite(gate["max_gradient_relative_l2"]) or not 0 <= gate["max_gradient_relative_l2"] <= .003
            or not math.isfinite(gate["minimum_gradient_cosine"]) or not .9999 <= gate["minimum_gradient_cosine"] <= 1):
        raise ValueError("Numerical gate rejected")
    expected = None if reference is None else reference["qualification"]["epoch_samples"]
    if phase in ("reference", "verify"):
        qualification = report["qualification"]
        if qualification["byte_identical_resume"] is not True or qualification["complete_corpus_each_update"] is not True:
            raise ValueError("Incomplete corpus/resume qualification")
        if len(qualification["epoch_samples"]) != 8 or len(qualification["final_checkpoint_sha256"]) != 64:
            raise ValueError("Incomplete training qualification")
        for i, sample in enumerate(qualification["epoch_samples"]):
            validate_sample(sample, None if expected is None else expected[i])
            if sample["supervised_targets"] != targets or sample["epoch"] != i + 1:
                raise ValueError("Update did not cover one complete supervised corpus")
        for split in ("validation_before", "validation_after"):
            value = qualification[split]
            if value["supervised_targets"] <= 0 or not all(math.isfinite(value[k]) for k in ("loss", "perplexity")):
                raise ValueError("Invalid held-out evaluation")
            if reference is not None:
                baseline = reference["qualification"][split]
                if value["supervised_targets"] != baseline["supervised_targets"]:
                    raise ValueError("Held-out targets differ")
                for key in ("loss", "perplexity"):
                    error = abs(value[key] - baseline[key])
                    if error > (3e-4 * max(1, abs(baseline[key])) if provider == "dynamis-gpu-throughput" else 0):
                        raise ValueError("Held-out reference differs")
    elif phase == "timing":
        if report["diagnostics"] is not None or len(report["samples"]) != 5 or expected is None:
            raise ValueError("Missing timing samples or mixed diagnostics")
        for i, sample in enumerate(report["samples"], 3):
            validate_sample(sample, expected[i])
            if "step_ns" not in sample:
                raise ValueError("Missing elapsed time")
    elif phase == "diagnostics":
        diagnostics = report["diagnostics"]
        if report["samples"] or not diagnostics or diagnostics["observed_peak_tensor_bytes"] < diagnostics["baseline_tensor_bytes"]:
            raise ValueError("Invalid untimed diagnostics")
    else:
        raise ValueError("Unknown phase")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--reference-python", required=True, type=Path)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--cohorts", default=",".join(COHORTS))
    parser.add_argument("--qualification-only", action="store_true")
    parser.add_argument("--forks", type=int, default=2)
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    with lock_for_variants(args.variants.split(",")):
        return measure(args, parser)


def measure(args, parser):
    variants, cohorts = args.variants.split(","), args.cohorts.split(",")
    if (not variants or len(set(variants)) != len(variants) or set(variants) - VARIANTS.keys()
            or variants[0] != "cpu-scalar" or not cohorts or len(set(cohorts)) != len(cohorts)
            or set(cohorts) - set(COHORTS) or args.forks < 2):
        parser.error("Select unique known cohorts/variants, CPU scalar first, and at least two forks")
    args.output = args.output.resolve()
    paths = {v: module_path(args.repository, v) for v in variants}
    hashes = {str(p): digest(p) for entries in paths.values() for p in entries if p.is_file()}
    classes = {str(p.relative_to(ROOT)): digest(p) for p in paths["cpu-scalar"][0].rglob("*.class")}
    survey_hash = digest(args.survey)
    args.output.mkdir(parents=True)
    metadata = {"schema": 1, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
                "artifact_sha256": hashes, "consumer_class_sha256": classes, "survey_sha256": survey_hash, "commands": []}

    def run(variant, name, arguments):
        command = java_command(paths[variant], variant)
        command[-1] = "example.nnjava.finetuning/example.DataEfficiencyConsumer"
        command += ["--output", str(args.output / name), *arguments]
        metadata["commands"].append(command)
        (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with (args.output / (name + ".log")).open("x") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)

    run("cpu-scalar", "prepare", ["--phase", "prepare", "--survey", str(args.survey.resolve())])
    prepared_path = args.output / "prepare/prepared.json"
    prepared, prepared_hash = json.loads(prepared_path.read_text()), digest(prepared_path)
    if prepared["context_parity_passed"] is not True or prepared["gradient_parity"]["passed"] is not True:
        raise ValueError("Context/objective/gradient packing gate failed")
    if len({value["context_sha256"] for value in prepared["layouts"].values()}) != 1:
        raise ValueError("Canonical supervised contexts changed")
    targets = prepared["math"]["unpacked-fixed"]["supervised_targets"]
    if any(value["supervised_targets"] != targets for value in prepared["math"].values()):
        raise ValueError("Mathematical target counts changed")
    independent_command = [reference_interpreter(args.reference_python), str(ROOT / "tools/pretrained/generate_data_efficiency_reference.py"),
                           "--prepared", str(prepared_path), "--output", str(args.output / "independent-reference.json")]
    metadata["independent_command"] = independent_command
    with (args.output / "independent-reference.log").open("x") as stream:
        subprocess.run(independent_command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600)
    independent = json.loads((args.output / "independent-reference.json").read_text())
    if independent["passed"] is not True or independent["prepared_sha256"] != prepared_hash:
        raise ValueError("Independent reference gate failed")
    payloads = {str(p): digest(p) for p in (args.output / "prepare").rglob("*") if p.is_file()}
    qualifications, references, diagnostics = {}, {}, {}

    def worker(variant, policy, cohort, phase, name):
        reference = args.output / (cohort + "-reference")
        run(variant, name, ["--phase", phase, "--prepared", str(prepared_path), "--cohort", cohort,
                            "--checkpoint-blocks", str(policy), "--provider", VARIANTS[variant][0], "--reference", str(reference)])
        report = json.loads((args.output / name / "report.json").read_text())
        validate_report(report, variant, phase, policy, cohort, prepared_hash, targets, references.get(cohort))
        return report

    cases = [(v, p, c) for c in cohorts for v in variants for p in (0, 2)]
    for variant, policy, cohort in cases:
        oracle = variant == "cpu-scalar" and policy == 0
        name = cohort + "-reference" if oracle else f"{cohort}-{variant}-p{policy}-verify"
        report = worker(variant, policy, cohort, "reference" if oracle else "verify", name)
        if oracle:
            references[cohort] = report
        elif variant not in ("cpu-scalar", "metal-throughput"):
            cpu = qualifications[f"{cohort}:cpu-scalar:{policy}"]
            if report["qualification"]["final_checkpoint_sha256"] != cpu["qualification"]["final_checkpoint_sha256"]:
                raise ValueError("Exact provider full checkpoint differs")
        qualifications[f"{cohort}:{variant}:{policy}"] = report

    samples = {f"{c}:{v}:{p}": [] for v, p, c in cases}
    if not args.qualification_only:
        for fork in range(args.forks):
            # Reverse the whole cohort/provider order on alternate forks; no concurrent GPU workers.
            for variant, policy, cohort in (cases if fork % 2 == 0 else cases[::-1]):
                key = f"{cohort}:{variant}:{policy}"
                report = worker(variant, policy, cohort, "timing", f"{cohort}-{variant}-p{policy}-timing-{fork}")
                samples[key].extend(dict(sample, fork=fork) for sample in report["samples"])
        for variant, policy, cohort in cases:
            diagnostics[f"{cohort}:{variant}:{policy}"] = worker(variant, policy, cohort, "diagnostics",
                    f"{cohort}-{variant}-p{policy}-diagnostics")["diagnostics"]
    if (any(digest(p) != h for p, h in hashes.items()) or any(digest(ROOT / p) != h for p, h in classes.items())
            or any(digest(p) != h for p, h in payloads.items()) or digest(args.survey) != survey_hash):
        raise ValueError("Worker inputs/artifacts changed during measurement")
    metadata["prepared_sha256"] = prepared_hash
    metadata["prepared_payload_sha256"] = payloads
    (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
    timing = {key: {"samples": values, "median_step_ms": statistics.median(s["step_ns"] for s in values) / 1e6,
                   "median_supervised_targets_per_second": statistics.median(s["supervised_targets_per_second"] for s in values),
                   "mean_materialized_input_slots": statistics.mean(s["materialized_input_slots"] for s in values),
                   "mean_padding_fraction": statistics.mean(1 - s["real_input_pairs"] / s["materialized_input_slots"] for s in values)}
              for key, values in samples.items() if values}
    summary = dict(metadata, accepted=True, qualification_only=args.qualification_only, cohorts=cohorts, variants=variants,
                   policies=[0, 2], supervised_targets_per_update=targets, model=prepared["model"], layouts=prepared["layouts"],
                   independent_reference=independent, qualifications=qualifications, timing=timing, diagnostics=diagnostics,
                   scope="Equal-corpus updates of a small configured decoder; distinct dropout/grouping trajectories per cohort; no pretrained-model or kernel speed claim.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accepted": True, "qualification_cases": len(qualifications), "timing_cases": len(timing), "supervised_targets_per_update": targets}))


if __name__ == "__main__":
    main()
