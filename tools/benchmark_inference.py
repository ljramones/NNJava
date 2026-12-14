#!/usr/bin/env python3
"""Run isolated real-model timing and diagnostics workers; write raw JSON plus comparable JSON/CSV summaries."""
from benchmark_support import DYNAMISGPU_VERSION, lock_for_variants, portable_evidence_on_exit
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NNJAVA_VERSION = ET.parse(ROOT / "pom.xml").getroot().findtext("{http://maven.apache.org/POM/4.0.0}version")
KERNELS_VERSION = ET.parse(ROOT / "pom.xml").findtext(".//{*}properties/{*}dynamismlkernels.version")
VARIANTS = {
    "cpu-scalar": ("vectrix", "fp32", False),
    "cpu-simd": ("vectrix", "fp32", True),
    "metal-exact": ("vectrix-gpu-exact", "fp32", False),
    "metal-throughput": ("dynamis-gpu-throughput", "fp32", False),
    "metal-paged": ("dynamis-gpu-throughput", "paged-fp16", False),
    "metal-replay": ("dynamis-gpu-throughput", "paged-fp16-replay", False),
    "metal-q4": ("dynamis-gpu-throughput", "fp32", False),
    "metal-q4-paged": ("dynamis-gpu-throughput", "paged-fp16", False),
    "metal-q4-replay": ("dynamis-gpu-throughput", "paged-fp16-replay", False),
}
QUANTIZED_VARIANTS = {"metal-q4", "metal-q4-paged", "metal-q4-replay"}
DEFAULT_VARIANTS = [v for v in VARIANTS if v not in QUANTIZED_VARIANTS]


def validate_reference_cohort(floating, quantized):
    """Weights/greedy trajectories may differ; tokenized prompts and budgets must match."""
    if any(floating[key] != quantized[key] for key in ("model", "revision", "files", "new_tokens")):
        raise ValueError("Floating and quantized references use different sources or generation budgets")
    prompts = lambda ref: [(case["prompt_tokens"], case["ids"]) for case in ref["cases"]]
    if prompts(floating) != prompts(quantized):
        raise ValueError("Floating and quantized references must use identical ordered prompts")
    if quantized.get("weights", {}).get("format") != "gguf-q4_0":
        raise ValueError("Expected an independent quantized reference")


def distribution(values):
    """Nearest-rank p95, ordinary median, and sample standard deviation. No confidence claim."""
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Metrics must be nonempty, positive and finite")
    ordered = sorted(values)
    return {"n": len(values), "minimum": ordered[0], "median": statistics.median(values),
            "mean": statistics.mean(values), "p95": ordered[math.ceil(.95 * len(values)) - 1],
            "maximum": ordered[-1], "sample_stddev": statistics.stdev(values) if len(values) > 1 else 0}


def summarize(reports, diagnostics):
    result = []
    for variant, workers in reports.items():
        lengths = [case["prompt_tokens"] for case in workers[0]["cases"]]
        for length in lengths:
            cases = [next(c for c in worker["cases"] if c["prompt_tokens"] == length) for worker in workers]
            samples = [sample for case in cases for sample in case["samples"]]
            item = {"variant": variant, "provider": workers[0]["provider"], "policy": workers[0]["policy"], "prompt_tokens": length,
                    "weight_format": workers[0].get("weight_format", "safetensors-fp32"),
                    "weight_sha256": workers[0].get("weight_sha256"), "weight_storage_bytes": workers[0].get("weight_storage_bytes"),
                    "reference_sha256": workers[0].get("reference_metadata_sha256"),
                    "forks": len(workers), "samples": len(samples),
                    "maximum_absolute_reference_error": max(c["correctness"]["maximum_absolute_error"] for c in cases),
                    "prefill_tokens_per_second": distribution([s["prefill_tokens_per_second"] for s in samples]),
                    "decode_tokens_per_second": distribution([s["decode_tokens_per_second"] for s in samples]),
                    "first_token_ms": distribution([s["first_token_ns"] / 1e6 for s in samples]),
                    "request_ms": distribution([s["request_ns"] / 1e6 for s in samples]),
                    "inter_token_ms": distribution([n / 1e6 for s in samples for n in s["inter_token_ns"]]),
                    "decode_by_cache_length": [
                        {"cache_tokens": length + step + 1,
                         "inter_token_ms": distribution([s["inter_token_ns"][step] / 1e6 for s in samples]),
                         "decode_call_ms": distribution([s["decode_call_ns"][step] / 1e6 for s in samples])}
                        for step in range(len(samples[0]["inter_token_ns"]))],
                    "diagnostics": next(c["diagnostics"] for c in diagnostics[variant]["cases"] if c["prompt_tokens"] == length)}
            result.append(item)
    return result


def classpath(repository, variant):
    provider, _, simd = VARIANTS[variant]
    def artifact(name, version=NNJAVA_VERSION, classifier=""):
        suffix = "-" + classifier if classifier else ""
        path = repository / "org/dynamisengine" / name / version / f"{name}-{version}{suffix}.jar"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    benchmark = ROOT / f"nnjava-benchmarks/target/nnjava-benchmarks-{NNJAVA_VERSION}.jar"
    if not benchmark.is_file():
        raise FileNotFoundError(f"Build -Pbenchmarks first: {benchmark}")
    paths = [benchmark, *[artifact(name) for name in ("nnjava-core", "nnjava-nn", "nnjava-transformer", "nnjava-io", "nnjava-formats", "nnjava-pretrained")]]
    paths += [artifact("vectrix-core", "5.0.0", "simd" if simd else ""), artifact("dynamis-ml-kernels-cpu", KERNELS_VERSION)]
    ns = "{http://maven.apache.org/POM/4.0.0}"
    jackson = ET.parse(ROOT / "nnjava-bom/pom.xml").getroot().findtext(f"{ns}properties/{ns}jackson.version")
    paths.append(repository / f"com/fasterxml/jackson/core/jackson-core/{jackson}/jackson-core-{jackson}.jar")
    if provider == "vectrix":
        paths.append(artifact("nnjava-backend-vectrix"))
    else:
        paths += [artifact("nnjava-backend-gpu"), artifact("dynamis-ml-kernels-gpu", KERNELS_VERSION)]
        paths += [artifact(name, DYNAMISGPU_VERSION) for name in ("dynamis-gpu-api", "dynamis-gpu-kernels", "dynamis-gpu-metal")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    parser.add_argument("--gguf", type=Path, help="Exported Q4_0 model.gguf for explicitly selected metal-q4 variants")
    parser.add_argument("--quantized-reference", type=Path, help="Independent reference for those exact GGUF bytes")
    parser.add_argument("--forks", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--max-heap", default="4g")
    parser.add_argument("--worker-timeout-seconds", type=int, default=900)
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    with lock_for_variants(args.variants.split(",")):
        return measure(args, parser)


def measure(args, parser):
    variants = args.variants.split(",")
    if any(v not in VARIANTS for v in variants) or len(set(variants)) != len(variants) or args.forks < 1 or args.warmups < 1 or args.iterations < 3 or args.worker_timeout_seconds < 1:
        parser.error("Choose unique known variants, positive forks/warm-ups and at least three iterations")
    has_quantized = any(v in QUANTIZED_VARIANTS for v in variants)
    if has_quantized and (args.gguf is None or args.quantized_reference is None):
        parser.error("metal-q4 variants require --gguf and --quantized-reference")
    if not has_quantized and (args.gguf is not None or args.quantized_reference is not None):
        parser.error("Select a metal-q4 variant when supplying quantized assets")
    floating = json.loads(args.reference.read_text())
    if "weights" in floating:
        parser.error("--reference must describe the floating source; use --quantized-reference for Q4_0")
    if has_quantized:
        quantized = json.loads(args.quantized_reference.read_text())
        validate_reference_cohort(floating, quantized)
        if hashlib.sha256(args.gguf.read_bytes()).hexdigest() != quantized["weights"]["sha256"]:
            parser.error("GGUF bytes differ from the quantized reference")
    references = {v: args.quantized_reference if v in QUANTIZED_VARIANTS else args.reference for v in variants}
    # Every worker reports every reference case, in order (the quantized reference has the same prompts): an empty or
    # partial case list is a validation failure, not a vacuous pass.
    expected_lengths = [case["prompt_tokens"] for case in floating["cases"]]
    if not expected_lengths:
        parser.error("The reference has no cases")
    reference_hashes = {v: hashlib.sha256(p.read_bytes()).hexdigest() for v, p in references.items()}
    weight_hashes = {v: quantized["weights"]["sha256"] if v in QUANTIZED_VARIANTS else floating["files"]["model.safetensors"] for v in variants}
    paths = {v: classpath(args.repository, v) for v in variants}
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory; existing evidence is never overwritten")
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    reference_digest = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    artifact_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in set(p for variant_paths in paths.values() for p in variant_paths)}
    reports, diagnostics, order = {v: [] for v in variants}, {}, []

    def worker(variant, phase, fork):
        provider, policy, simd = VARIANTS[variant]
        output = args.output / f"{variant}-{phase}-{fork}.json"
        command = ["java", "-Xms256m", "-Xmx" + args.max_heap]
        if simd:
            command += ["--add-modules", "jdk.incubator.vector"]
        if provider != "vectrix":
            command += ["--enable-native-access=ALL-UNNAMED"]
        command += ["-cp", os.pathsep.join(map(str, paths[variant])), "org.dynamisengine.nn.bench.InferenceBenchmark",
                    "--model-dir", str(args.model_dir.resolve()), "--reference", str(references[variant].resolve()), "--output", str(output.resolve()),
                    "--provider", provider, "--policy", policy, "--phase", phase, "--warmups", str(args.warmups), "--iterations", str(args.iterations)]
        if variant in QUANTIZED_VARIANTS:
            command += ["--gguf", str(args.gguf.resolve())]
        entry = {"variant": variant, "phase": phase, "fork": fork, "command": command,
                 "host_load_before": os.getloadavg() if hasattr(os, "getloadavg") else None}
        order.append(entry)
        print(f"Starting {variant}, {phase}, fork {fork}", flush=True)
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.worker_timeout_seconds)
        entry["host_load_after"] = os.getloadavg() if hasattr(os, "getloadavg") else None
        data = json.loads(output.read_text())
        expected = (provider, policy, simd, phase, args.warmups, args.iterations)
        actual = tuple(data[k] for k in ("provider", "policy", "simd", "phase", "warmups", "iterations"))
        weight_format = "gguf-q4_0" if variant in QUANTIZED_VARIANTS else "safetensors-fp32"
        if (actual != expected or data["reference_metadata_sha256"] != reference_hashes[variant]
                or data["weight_format"] != weight_format or data["weight_sha256"] != weight_hashes[variant]
                or [c["prompt_tokens"] for c in data["cases"]] != expected_lengths
                or any(not c["correctness"]["passed"] for c in data["cases"])):
            raise ValueError(f"Worker identity or validation mismatch: {variant}")
        return data

    # Rotate which path goes first between forks; hardware runs remain sequential.
    for fork in range(args.forks):
        rotated = variants[fork % len(variants):] + variants[:fork % len(variants)]
        for variant in rotated:
            reports[variant].append(worker(variant, "timing", fork))
    for variant in variants:
        diagnostics[variant] = worker(variant, "diagnostics", 0)
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest for p, digest in artifact_hashes.items()):
        raise ValueError("A benchmark/dependency artifact changed during measurement")
    if hashlib.sha256(args.reference.read_bytes()).hexdigest() != reference_digest:
        raise ValueError("Reference metadata changed during measurement")
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != reference_hashes[v] for v, p in references.items()):
        raise ValueError("A variant reference changed during measurement")
    if has_quantized and hashlib.sha256(args.gguf.read_bytes()).hexdigest() != quantized["weights"]["sha256"]:
        raise ValueError("GGUF changed during measurement")
    summary = {"schema": 1, "source_commit": source_commit, "working_tree_dirty": dirty, "worker_timeout_seconds": args.worker_timeout_seconds,
               "benchmark_jar_sha256": artifact_hashes[str(paths[variants[0]][0])], "classpath_sha256": artifact_hashes,
               "host": platform.platform(), "reference_sha256": reference_digest,
               "variant_reference_sha256": reference_hashes, "variant_weight_sha256": weight_hashes,
               "sampling": "Greedy; identical prompts and token budgets. Floating and Q4_0 use separate pinned weights and independent expected trajectories; token IDs may differ across weight formats.",
               "statistics_policy": "Raw repeated samples retained; ordinary median, nearest-rank p95, sample standard deviation; no confidence interval or cross-machine claim",
               "diagnostics_policy": "Separate fresh-JVM diagnostic workers; owner-thread observed memory high-water marks, not driver-wide peak guarantees; transfers exclude mapped metadata writes and implicit staging/parameter traffic",
               "execution_order": order, "cases": summarize(reports, diagnostics)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = ["variant", "prompt_tokens", "forks", "samples", "prefill_tokens_per_second", "decode_tokens_per_second", "first_token_ms", "request_ms", "inter_token_p95_ms", "observed_gpu_pool_used_high_water_bytes", "weight_format", "weight_storage_bytes"]
    with (args.output / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n"); writer.writeheader()
        for item in summary["cases"]:
            row = {k: item[k] for k in columns[:4]}
            row.update({"weight_format": item["weight_format"], "weight_storage_bytes": item["weight_storage_bytes"]})
            row.update({k: item[k]["median"] for k in columns[4:8]})
            row["inter_token_p95_ms"] = item["inter_token_ms"]["p95"]
            native = item["diagnostics"]["native"]
            row["observed_gpu_pool_used_high_water_bytes"] = native["observed_high_water"]["usedBytes"] if native else ""
            writer.writerow(row)
            print(f"{item['variant']:18} {item['prompt_tokens']:4} prompt: prefill {row['prefill_tokens_per_second']:.2f}, decode {row['decode_tokens_per_second']:.2f} tok/s, first token {row['first_token_ms']:.2f} ms", flush=True)
    print(f"Evidence written to {args.output}")


if __name__ == "__main__":
    main()
