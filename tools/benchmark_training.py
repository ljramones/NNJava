#!/usr/bin/env python3
"""Run correctness-gated training workers in fresh JVMs; timing and diagnostics are separate passes."""
from benchmark_support import DYNAMISGPU_VERSION, lock_for_variants, portable_evidence_on_exit
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess

from benchmark_inference import ROOT, NNJAVA_VERSION, classpath, distribution

VARIANTS = {"cpu-scalar": ("vectrix", False), "cpu-simd": ("vectrix", True),
            "metal-exact": ("vectrix-gpu-exact", False), "metal-throughput": ("dynamis-gpu-throughput", False)}


def validate_report(report, provider, phase, simd, config, warmups, iterations):
    identity = (report["schema"], report["provider"], report["phase"], report["simd"], report["configuration"], report["warmups"], report["iterations"])
    if identity != (1, provider, phase, simd, config, warmups, iterations):
        raise ValueError("Training worker identity/configuration mismatch")
    gate = report["correctness"]
    if (gate["passed"] is not True or gate["compared_values"] < 1 or not math.isfinite(gate["max_absolute_error"])
            or gate["max_absolute_error"] < 0 or provider != "dynamis-gpu-throughput" and gate["max_absolute_error"] != 0):
        raise ValueError("Training correctness gate did not pass")
    if report["reference_steps"] != 3 or report["vectrix"] != "5.0.0" or report["dynamisgpu"] != (None if provider == "vectrix" else DYNAMISGPU_VERSION):
        raise ValueError("Unexpected training reference/dependency contract")
    if (len(report["initial_parameters_sha256"]) != 64 or not report["corpus_identity"].startswith("sha256:")
            or not report["precision"].startswith("FP32")):
        raise ValueError("Missing training cohort/precision identity")
    samples = report["samples"]
    if phase == "diagnostics":
        if samples or not report["diagnostics"]:
            raise ValueError("Diagnostics must have its own untimed report")
    else:
        if len(samples) != iterations or report["diagnostics"] is not None:
            raise ValueError("Missing timing samples or instrumentation mixed into timing")
        for i, sample in enumerate(samples):
            tokens = config["batch"] * config["accumulation"] * config["sequence"] - 1
            if (sample["iteration"] != i or sample["optimizer_step"] != 3 + warmups + i + 1
                    or sample["valid_tokens"] != tokens or sample["step_ns"] <= 0
                    or not math.isfinite(sample["loss"]) or not math.isfinite(sample["valid_tokens_per_second"])
                    or not math.isclose(sample["valid_tokens_per_second"], tokens * 1e9 / sample["step_ns"], rel_tol=1e-12)):
                raise ValueError("Invalid measured training step/counts")


def summarize(reports):
    cohorts = {(json.dumps(r["configuration"], sort_keys=True), r["corpus_identity"], r["initial_parameters_sha256"])
               for runs in reports.values() for r in runs}
    if len(cohorts) != 1:
        raise ValueError("Cannot compare different training cohorts")
    result = []
    for variant, runs in reports.items():
        samples = [sample for run in runs for sample in run["samples"]]
        result.append({"variant": variant, "forks": len(runs), "samples": len(samples),
                       "step_ms": distribution([sample["step_ns"] / 1e6 for sample in samples]),
                       "valid_tokens_per_second": distribution([sample["valid_tokens_per_second"] for sample in samples]),
                       "maximum_reference_error": max(run["correctness"]["max_absolute_error"] for run in runs)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--forks", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--worker-timeout-seconds", type=int, default=900)
    parser.add_argument("--checkpoint-blocks", type=int, default=0, help="Adjacent decoder blocks per recomputed segment; zero disables")
    for name, default in [("width", 32), ("vocabulary", 64), ("sequence", 16), ("batch", 2), ("accumulation", 2), ("blocks", 2)]:
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    with lock_for_variants(args.variants.split(",")):
        return measure(args, parser)


def measure(args, parser):
    variants = args.variants.split(",")
    config = {name: getattr(args, name) for name in ("width", "vocabulary", "sequence", "batch", "accumulation", "blocks")}
    if args.checkpoint_blocks > 0:
        config["checkpoint_blocks"] = args.checkpoint_blocks
    if (not variants or len(variants) != len(set(variants)) or any(v not in VARIANTS for v in variants)
            or args.forks < 1 or args.warmups < 1 or args.iterations < 3 or args.worker_timeout_seconds < 1
            or min(config.values()) < 1 or args.width < 8 or args.width % 8 or args.vocabulary < 8 or args.sequence < 4
            or args.checkpoint_blocks < 0 or args.batch * args.accumulation * args.sequence > 1_048_576):
        parser.error("Choose bounded dimensions, unique known variants, positive forks/warmups and at least three samples")
    paths = {}
    for variant in variants:
        paths[variant] = classpath(args.repository, variant)
        # All benchmark workers build an independent CPU oracle outside measured execution.
        for name in ("nnjava-data", "nnjava-training", "nnjava-backend-vectrix"):
            path = args.repository / "org/dynamisengine" / name / NNJAVA_VERSION / f"{name}-{NNJAVA_VERSION}.jar"
            if not path.is_file():
                raise FileNotFoundError(path)
            if path not in paths[variant]:
                paths[variant].append(path)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory; existing evidence is never overwritten")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for entries in paths.values() for p in entries}
    metadata = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
                "platform": platform.platform(), "configuration": config, "classpath_sha256": hashes, "order": []}
    reports = {variant: [] for variant in variants}
    diagnostics = {}

    def worker(variant, phase, fork):
        provider, simd = VARIANTS[variant]
        output = (args.output / f"{variant}-{phase}-{fork}.json").resolve()
        command = ["java", "-Xms256m", "-Xmx2g"]
        if simd:
            command += ["--add-modules", "jdk.incubator.vector"]
        if provider != "vectrix":
            command += ["--enable-native-access=ALL-UNNAMED"]
        command += ["-cp", os.pathsep.join(str(p.resolve()) for p in paths[variant]), "org.dynamisengine.nn.bench.TrainingBenchmark",
                    "--provider", provider, "--phase", phase, "--output", str(output), "--warmups", str(args.warmups), "--iterations", str(args.iterations)]
        for name, value in config.items():
            command += ["--" + name.replace("_", "-"), str(value)]
        entry = {"variant": variant, "phase": phase, "fork": fork, "command": command, "load_before": os.getloadavg()}
        metadata["order"].append(entry)
        (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Starting training {variant}, {phase}, fork {fork}", flush=True)
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.worker_timeout_seconds)
        entry["load_after"] = os.getloadavg()
        report = json.loads(output.read_text())
        validate_report(report, provider, phase, simd, config, args.warmups, args.iterations)
        return report

    for fork in range(args.forks):
        order = variants[fork % len(variants):] + variants[:fork % len(variants)]
        for variant in order:
            reports[variant].append(worker(variant, "timing", fork))
    for variant in variants:
        diagnostics[variant] = worker(variant, "diagnostics", 0)
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != checksum for p, checksum in hashes.items()):
        raise ValueError("Benchmark artifacts changed during measurement")
    cohort = next(iter(reports.values()))[0]
    if any((r["corpus_identity"], r["initial_parameters_sha256"]) != (cohort["corpus_identity"], cohort["initial_parameters_sha256"]) for r in diagnostics.values()):
        raise ValueError("Diagnostics and timing use different corpora/initial weights")
    summary = {"schema": 1, "accepted": True, **metadata, "corpus_identity": cohort["corpus_identity"],
               "initial_parameters_sha256": cohort["initial_parameters_sha256"], "results": summarize(reports),
               "diagnostics": {v: r["diagnostics"] for v, r in diagnostics.items()},
               "scope": "Small deterministic FP32 training workload; end-to-end synchronized Trainer steps. CPU oracle, initial loading and separate diagnostic passes excluded from timing. Not real-model training throughput."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "commands.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for result in summary["results"]:
        print(f"{result['variant']}: median {result['step_ms']['median']:.3f} ms, {result['valid_tokens_per_second']['median']:.1f} valid tokens/s")


if __name__ == "__main__":
    main()
