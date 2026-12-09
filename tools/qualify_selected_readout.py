#!/usr/bin/env python3
"""Qualify and measure dense/selected pretrained readout, with an all-supervised control."""
from benchmark_support import lock_for_variants, portable_evidence_on_exit
import argparse
import array
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import qualify_pretrained_finetuning as q
import benchmark_data_efficiency as control


def validate_projection(report, selected, phase):
    if report["configuration"].get("selected_targets") is not selected:
        raise ValueError("Pretrained readout policy differs")
    samples = report["samples"] if phase == "timing" else [report["diagnostics"]] if phase == "diagnostics" else []
    for sample in samples:
        if (sample["supervised_tokens"] != 4 or sample["processed_token_slots"] != 64
                or sample["projected_positions"] != (4 if selected else 64)):
            raise ValueError("Changed targets, decoder work or projected-position count")


def tensors(directory, description):
    name = description["file"]
    if Path(name).name != name or q.digest(directory / name) != description["sha256"]:
        raise ValueError("Mathematical float payload changed")
    raw = array.array("f"); raw.frombytes((directory / name).read_bytes())
    if sys.byteorder != "little": raw.byteswap()
    result, end = {}, 0
    for name, item in sorted(description["tensors"].items()):
        if item["offset"] != end or item["offset"] % 4 or math.prod(item["shape"]) != item["elements"]:
            raise ValueError("Invalid mathematical payload descriptor")
        end += item["elements"] * 4
        if end > len(raw) * 4: raise ValueError("Truncated mathematical payload")
        result[name] = memoryview(raw)[item["offset"] // 4:end // 4]
    if end != len(raw) * 4: raise ValueError("Trailing mathematical payload")
    return result


def compare_values(expected, actual, gradient=False):
    if len(expected) != len(actual): raise ValueError("Mathematical tensor length differs")
    maximum, difference, reference, norm, dot = 0., 0., 0., 0., 0.
    for x, y in zip(expected, actual):
        error = abs(x - y)
        if not math.isfinite(x) or not math.isfinite(y) or error > 3e-4 * max(1, abs(x)):
            raise ValueError("Dense/selected absolute gate failed")
        maximum = max(maximum, error); difference += error * error; reference += x*x; norm += y*y; dot += x*y
    relative, cosine = 0., 1.
    if gradient and reference > 1e-20:
        relative = math.sqrt(difference/reference); cosine = min(1., dot/math.sqrt(reference*norm)) if norm else 0.
        if relative > .003 or cosine < .9999: raise ValueError("Dense/selected gradient direction/L2 gate failed")
    return {"values": len(expected), "max_absolute_error": maximum, "gradient_relative_l2": relative, "gradient_cosine": cosine}


def compare_initial(dense, selected):
    a = json.loads((dense / "report.json").read_text())["qualification"]["independent_export"]
    b = json.loads((selected / "report.json").read_text())["qualification"]["independent_export"]
    if a["adapters"]["sha256"] != b["adapters"]["sha256"]: raise ValueError("Initial adapter weights differ")
    logits_a, logits_b = tensors(dense, a["logits"])["logits"], tensors(selected, b["logits"])["logits"]
    shape = a["logits"]["tensors"]["logits"]["shape"]; width = shape[-1]; rows = b["selected_indices"]
    if not rows or rows != sorted(set(rows)) or rows[0] < 0 or rows[-1] >= math.prod(shape[:-1]): raise ValueError("Invalid selected reference indexes")
    expected = [x for row in rows for x in logits_a[row*width:(row+1)*width]]
    result = {"passed": True, "logits": compare_values(expected, logits_b), "loss": compare_values([a["loss"]], [b["loss"]]), "gradients": {}}
    gradients_a, gradients_b = tensors(dense, a["gradients"]), tensors(selected, b["gradients"])
    if gradients_a.keys() != gradients_b.keys(): raise ValueError("Gradient parameter coverage differs")
    for name, values in gradients_a.items(): result["gradients"][name] = compare_values(values, gradients_b[name], True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--reference-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repository", type=Path, default=Path.home()/".m2/repository")
    parser.add_argument("--qualification-only", action="store_true")
    parser.add_argument("--reuse-qualification", type=Path, help="Reuse accepted real-model cohort qualification with identical artifacts/classes/recipe")
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    with lock_for_variants(q.VARIANTS) as lock_fd:
        return measure(args, lock_fd)


def measure(args, lock_fd):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    paths = {v: q.module_path(args.repository, v) for v in q.VARIANTS}
    identity = {"schema": 1, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=q.ROOT, text=True).strip(),
                "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=q.ROOT, text=True)),
                "artifact_sha256": {str(p): q.digest(p) for entries in paths.values() for p in entries if p.is_file()},
                "consumer_class_sha256": {str(p): q.digest(p) for p in paths["cpu-scalar"][0].rglob("*.class")},
                "program_sha256": {str(p): q.digest(p) for p in (Path(__file__).resolve(), q.ROOT/"tools/qualify_pretrained_finetuning.py",
                    q.ROOT/"tools/pretrained/generate_finetuning_reference.py", q.ROOT/"tools/pretrained/generate_data_efficiency_reference.py")}, "commands": [],
                "qualification_execution": "Dense/selected qualification processes may overlap; all timing and diagnostic workers run sequentially."}

    def record(command):
        identity["commands"].append(command); (args.output/"commands.json").write_text(json.dumps(identity, indent=2)+"\n")

    def java(variant, name, main, arguments):
        command = q.java_command(paths[variant], variant); command[-1] = "example.nnjava.finetuning/example."+main
        command += ["--output", str(args.output/name), *arguments]; record(command)
        print("Starting "+name, flush=True)
        with (args.output/(name+".log")).open("x") as stream:
            subprocess.run(command, cwd=q.ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)
        return json.loads((args.output/name/"report.json").read_text()) if main != "DataEfficiencyConsumer" or "prepare" not in arguments else None

    def independent(script, name, arguments):
        command = [q.reference_interpreter(args.reference_python), str(q.ROOT/"tools/pretrained"/script), "--output", str(args.output/(name+".json")), *arguments]; record(command)
        with (args.output/(name+".log")).open("x") as stream:
            subprocess.run(command, cwd=q.ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600)
        result = json.loads((args.output/(name+".json")).read_text())
        if result["passed"] is not True: raise ValueError("Independent reference rejected")
        return result

    # Fail fast on the new compact-target export and full-parameter mathematical control.
    control_fixture = q.ROOT/"tools/pretrained/selected-control.json"; identity["control_fixture_sha256"] = q.digest(control_fixture)
    java("cpu-scalar", "control-prepare", "DataEfficiencyConsumer", ["--phase", "prepare", "--survey", str(control_fixture), "--cohort-family", "all-supervised"])
    control_prepared = args.output/"control-prepare/prepared.json"; prepared_control = json.loads(control_prepared.read_text()); control_hash = q.digest(control_prepared)
    if not prepared_control["context_parity_passed"] or not prepared_control["gradient_parity"]["passed"]: raise ValueError("All-supervised objective/gradient parity failed")
    control_independent = independent("generate_data_efficiency_reference.py", "control-independent", ["--prepared", str(control_prepared)])

    # Complete both original real-model qualification matrices before timing.
    jobs = []
    # Both child controllers run under this qualification's already held lock.
    child_lock = {} if lock_fd is None else {
        "pass_fds": (lock_fd,), "env": {**os.environ, "DYNAMISGPU_BENCHMARK_LOCK_FD": str(lock_fd)}
    }
    for cohort in ("dense", "selected"):
        command = [sys.executable, str(q.ROOT/"tools/qualify_pretrained_finetuning.py"), "--model-dir", str(args.model_dir.resolve()),
                   "--repository", str(args.repository.resolve()), "--output", str(args.output/cohort), "--qualification-only", "--reference-python", q.reference_interpreter(args.reference_python)]
        if cohort == "selected": command += ["--selected-targets"]
        if args.reuse_qualification: command += ["--reuse-qualification", str((args.reuse_qualification/cohort).resolve())]
        record(command); stream = (args.output/(cohort+"-qualification.log")).open("x")
        jobs.append((cohort, subprocess.Popen(command, cwd=q.ROOT, stdout=stream, stderr=subprocess.STDOUT, **child_lock), stream))
        print("Starting "+cohort+" pretrained qualification", flush=True)
    failures = []
    for cohort, process, stream in jobs:
        try:
            if process.wait(timeout=7200): failures.append(cohort)
        finally: stream.close()
    if failures: raise RuntimeError("Pretrained qualification failed: "+", ".join(failures))
    qualified = {c: json.loads((args.output/c/"summary.json").read_text()) for c in ("dense", "selected")}
    golden_path = q.ROOT/"docs/evidence/matrix-scratch-reuse-2026-11-28/summary.json"; golden = json.loads(golden_path.read_text())
    for cohort, summary in qualified.items():
        if not summary["accepted"] or summary["source_dirty"] or len(summary["qualification"]) != 8: raise ValueError("Incomplete/dirty pretrained qualification")
        for key, report in summary["qualification"].items():
            validate_projection(report, cohort == "selected", "verify")
            if cohort == "dense" and report["qualification"]["final_checkpoint_sha256"] != golden["qualification"][key]["qualification"]["final_checkpoint_sha256"]:
                raise ValueError("Original dense checkpoint changed: "+key)
    dense_prepared = json.loads((args.output/"dense/prepare/prepared.json").read_text()); selected_prepared = json.loads((args.output/"selected/prepare/prepared.json").read_text())
    if dense_prepared["initial_adapter_sha256"] != selected_prepared["initial_adapter_sha256"] or dense_prepared["data"] != selected_prepared["data"]:
        raise ValueError("Readout cohorts changed weights or corpus")
    initial = {}
    for cohort in ("dense", "selected"):
        prepared = args.output/cohort/"prepare/prepared.json"
        java("cpu-scalar", cohort+"-initial", "PretrainedFineTuningConsumer", ["--phase", "initial-reference", "--model-dir", str(args.model_dir.resolve()), "--prepared", str(prepared)])
        initial[cohort] = independent("generate_finetuning_reference.py", cohort+"-initial-independent", ["--model-dir", str(args.model_dir.resolve()), "--prepared", str(prepared), "--reference-dir", str(args.output/(cohort+"-initial"))])
    parity = compare_initial(args.output/"dense-initial", args.output/"selected-initial")
    (args.output/"initial-parity.json").write_text(json.dumps(parity, indent=2)+"\n")

    # A small fully trainable decoder with no padding isolates the all-supervised overhead control.
    references, control_qualification = {}, {}

    def control_worker(variant, cohort, phase, name):
        reference = args.output/(cohort+"-reference")
        report = java(variant, name, "DataEfficiencyConsumer", ["--phase", phase, "--prepared", str(control_prepared), "--cohort", cohort,
                    "--provider", q.VARIANTS[variant][0], "--checkpoint-blocks", "0", "--reference", str(reference)])
        control.validate_report(report, variant, phase, 0, cohort, control_hash, 256, references.get(cohort))
        samples = report.get("samples", []) if phase == "timing" else [report["diagnostics"]["epoch_work"]] if phase == "diagnostics" else report["qualification"]["epoch_samples"]
        for sample in samples:
            if any(sample[k] != 256 for k in ("projected_positions", "supervised_targets", "materialized_input_slots", "real_input_pairs")):
                raise ValueError("All-supervised control changed decoder/projected work")
        return report
    for cohort in ("all-dense", "all-selected"):
        for variant in q.VARIANTS:
            oracle = variant == "cpu-scalar"
            report = control_worker(variant, cohort, "reference" if oracle else "verify", cohort+"-reference" if oracle else cohort+"-"+variant+"-verify")
            if oracle: references[cohort] = report
            elif variant != "metal-throughput" and report["qualification"]["final_checkpoint_sha256"] != references[cohort]["qualification"]["final_checkpoint_sha256"]:
                raise ValueError("Exact all-supervised checkpoint differs")
            control_qualification[cohort+":"+variant] = report

    def real_worker(variant, policy, cohort, phase, name):
        prepared = args.output/cohort/"prepare/prepared.json"
        report = java(variant, name, "PretrainedFineTuningConsumer", ["--phase", phase, "--model-dir", str(args.model_dir.resolve()), "--prepared", str(prepared),
                    "--reference", str(args.output/cohort/"reference"), "--provider", q.VARIANTS[variant][0], "--checkpoint-blocks", str(policy), "--warmups", "3", "--iterations", "5"])
        q.validate_report(report, variant, phase, policy, q.digest(prepared)); validate_projection(report, cohort == "selected", phase)
        return report

    timing, diagnostics = {}, {}
    groups = [("pretrained", v, p) for v in q.VARIANTS for p in (0, 2)]+[("control", v, 0) for v in q.VARIANTS]
    if not args.qualification_only:
        for fork in range(2):
            for family, variant, policy in (groups if fork == 0 else groups[::-1]):
                cohorts = ("dense", "selected") if family == "pretrained" else ("all-dense", "all-selected")
                for cohort in (cohorts if fork == 0 else cohorts[::-1]):
                    name = f"{cohort}-{variant}-p{policy}-timing-{fork}"
                    report = real_worker(variant, policy, cohort, "timing", name) if family == "pretrained" else control_worker(variant, cohort, "timing", name)
                    timing.setdefault(f"{cohort}:{variant}:{policy}", []).append(report)
        for family, variant, policy in groups:
            for cohort in (("dense", "selected") if family == "pretrained" else ("all-dense", "all-selected")):
                name = f"{cohort}-{variant}-p{policy}-diagnostics"
                report = real_worker(variant, policy, cohort, "diagnostics", name) if family == "pretrained" else control_worker(variant, cohort, "diagnostics", name)
                diagnostics[f"{cohort}:{variant}:{policy}"] = report["diagnostics"]
    for mapping in (identity["artifact_sha256"], identity["consumer_class_sha256"], identity["program_sha256"]):
        if any(q.digest(Path(path)) != value for path, value in mapping.items()): raise ValueError("Measurement artifacts/classes/programs changed")
    if q.digest(control_fixture) != identity["control_fixture_sha256"]: raise ValueError("Control corpus changed")
    summary = dict(identity, accepted=True, qualification_only=args.qualification_only, pretrained_qualification=qualified, control_qualification=control_qualification,
                   initial_independent=initial, initial_parity=parity, control_independent=control_independent,
                   results={key: {"median_step_ms": statistics.median(s["step_ns"] for r in runs for s in r["samples"])/1e6,
                           "median_targets_per_second": statistics.median(s.get("supervised_tokens_per_second", s.get("supervised_targets_per_second")) for r in runs for s in r["samples"]),
                           "reports": runs, "diagnostics": diagnostics[key]} for key, runs in timing.items()},
                   scope="Same real pretrained weights/corpus/recipe in two explicit readout cohorts; separate small all-supervised full-parameter control. Independent references, original dense hashes and per-policy exact/bounded gates retained; no model-quality or large-corpus claim.")
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"accepted": True, "pretrained_cases": 16, "control_cases": 8, "timing_cases": len(timing)}))


if __name__ == "__main__": main()
