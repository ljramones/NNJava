#!/usr/bin/env python3
"""Run the per-tier Q4-FP16-LONG acceptance on Metal: correctness only, no timing.

SmolLM2-135M Q4_0, 512 prompt tokens and 40 greedy tokens, paged FP16 KV, ordinary and recorded decode.

- Throughput tier: default DynamisGPU kernels against the original FP32-attention CPU oracle. Greedy IDs equal and
  maximum absolute logit error <= 0.050; violations of 0.03 + 0.003 * |reference| are recorded, not fatal.
- Exact tier: DynamisGPU reproducible mode (-Ddynamisgpu.reproducible=true). Its gate is the CPU twin (Larry 2026-12-12,
  option (c)): every logit row of the GPU's trajectory equals ExactTierCpuTwin's byte for byte, on the routes the twin
  computes (ExactTierGate decides; this tool runs it and reads its result file, and a missing result is an error of its
  own). Both policies; paged-fp16-replay must re-record every decode step. A tolerance check against the torch FP32
  reference (ExpressoInference's llama.cpp logit thresholds) is reported beside it and must hold too.
- metal-q4-fixed (run with the throughput tier): default kernels with fixed FP32 KV against the same FP32-attention
  oracle. Greedy IDs equal and maximum absolute logit error <= 0.048; relative-gate violations are recorded
  (docs/q4-fixed-fp32-kv-2026-12-09.md). Attention runs as generic matrix products, so no fused attention kernel may run.

The throughput gates live in the Java worker (InferenceBenchmark) and the exact tier's in ExactTierGate (nnjava-benchmarks
test classes, built by -Pbenchmarks without -Dmaven.test.skip); this tool pins the reference identities, runs each tier in
fresh JVMs, confirms from native dispatch labels which attention kernel ran, and writes summary.json.
See docs/q4-fp16-long-tiers-2026-12-08.md for the fixtures and how to regenerate them, and
docs/q4-fixed-fp32-kv-2026-12-09.md for how both bounds are derived from the spread across summation orders.
"""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmark_inference import classpath
from benchmark_support import lock_for_variants, portable_evidence_on_exit

ROOT = Path(__file__).resolve().parents[1]
PROVIDER = "dynamis-gpu-throughput"
POLICIES = ("paged-fp16", "paged-fp16-replay")
COMPARED_LOGITS = 40 * 49152
GGUF_SHA256 = "1467d130fb0255723d7e92a74aa0707828e1f22dc22674fcd3c4f8bc6ea49709"
# Reference metadata pins each logit payload, model file and weight hash in turn.
TIERS = {
    "throughput": {"reference": "fp32-attention/benchmark-reference.json",
                   "reference_sha256": "c551e538a7f6daf53559275053b84b429ba46e7477c48edc559f040cb6b54411",
                   "jvm": [], "gate": "throughput-q4-paged-bound", "precision_matched": False, "bound": .050},
    # The exact tier's gate is the CPU twin; its pinned reference is only the source of the prompt and the declared greedy ids.
    "exact": {"reference": "exact-tier/exact-tier-reference.json",
              "reference_sha256": "887064339cfc44aff63aba3d80d076343092b50a60e4f99833dbf98a56cc05ad",
              "jvm": ["-Ddynamisgpu.reproducible=true"], "gate": "exact-tier-twin-bytes"},
}
# The exact tier's trajectory: the 512-token prompt and 40 greedy tokens, the prefill's last row and 39 decodes.
EXACT_CASE, EXACT_ROWS = "512:39", 40
TWIN_RESULT = "exact-tier-twin.json"
TWIN_CLASSES = ROOT / "nnjava-benchmarks/target/test-classes"
TWIN_CLASS_FILES = ("ExactTierCpuTwin", "ExactTierGate", "ExactTierGpuLogits", "ExactTierTrajectory", "DispatchLabelTrace")
# ExpressoInference scripts/checkpoint.py:26-37 (compare, at 2c329f5), its llama.cpp logit gate per position: max |error| <= 1,
# RMS error <= 0.15, KL(reference || result) <= 0.01 nats, and each top-1 among the other's top 5.
TORCH_TOLERANCE = {"max_abs": 1.0, "rms": .15, "kl_nats": .01, "top": 5}
# metal-q4-fixed: the same Q4_0 weights with fixed FP32 KV, checked against the throughput oracle (2026-12-09).
FIXED_POLICY = "fp32"
FIXED = {"gate": "throughput-q4-fixed-bound", "bound": .048}
MATRIX_PREFILL = "dispatch_label:attention.flash.simdgroup"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(tier, policy, fixtures, output, paths, max_heap):
    """The worker command of a throughput-tier run; the exact tier runs the twin (twin_command, gate_command)."""
    if tier != "throughput":
        raise ValueError(f"{tier}: only the throughput tier runs the reference worker")
    settings = TIERS[tier]
    return (["java", "-Xms256m", "-Xmx" + max_heap, "--enable-native-access=ALL-UNNAMED", *settings["jvm"],
             "-cp", os.pathsep.join(map(str, paths)), "org.dynamisengine.nn.bench.InferenceBenchmark",
             "--model-dir", str(fixtures / "smollm2-135m"), "--reference", str(fixtures / settings["reference"]),
             "--gguf", str(fixtures / "fp32-attention/model.gguf"), "--output", str(output),
             "--provider", PROVIDER, "--policy", policy, "--phase", "diagnostics", "--warmups", "1", "--iterations", "3"])


def attention_labels(report):
    executed = report["cases"][0]["diagnostics"]["native"]["executed"]
    return {key: value for key, value in executed.items() if key.startswith("dispatch_label:attention.")}


def runs(tiers):
    """The reference-worker runs: both paged policies of the throughput tier, plus metal-q4-fixed. The exact tier runs its
    twin trajectories and gate instead (twin_command, gate_command), for both paged policies."""
    return [("throughput", policy) for policy in (*POLICIES, FIXED_POLICY)] if "throughput" in tiers else []


def twin_classpath(paths):
    """The worker classpath plus the nnjava-benchmarks test classes, which hold the exact tier's twin and gate."""
    missing = [name for name in TWIN_CLASS_FILES if not (TWIN_CLASSES / f"org/dynamisengine/nn/bench/{name}.class").is_file()]
    if missing:
        raise FileNotFoundError(f"Build -Pbenchmarks with test classes (no -Dmaven.test.skip): missing {missing} in {TWIN_CLASSES}")
    return [*paths, TWIN_CLASSES]


def twin_digest():
    """One SHA-256 over the twin's class files, for the summary's provenance."""
    sha = hashlib.sha256()
    for path in sorted((TWIN_CLASSES / "org/dynamisengine/nn/bench").glob("*.class")):
        if path.name.split("$")[0].removesuffix(".class") in TWIN_CLASS_FILES:
            sha.update(path.name.encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def twin_command(policy, fixtures, dumps, paths, max_heap):
    """The exact tier's GPU trajectory (ExactTierGpuLogits) for one policy, written to dumps."""
    return (["java", "-Xms256m", "-Xmx" + max_heap, "--enable-native-access=ALL-UNNAMED", *TIERS["exact"]["jvm"],
             f"-Dnnjava.twin.policy={policy}", "-cp", os.pathsep.join(map(str, paths)),
             "org.dynamisengine.nn.bench.ExactTierGpuLogits", str(fixtures), str(dumps), EXACT_CASE])


def gate_command(fixtures, result, dumps, paths, max_heap):
    """The exact tier's gate (ExactTierGate): the CPU twin over every trajectory in dumps, deciding into result."""
    return (["java", "-Xms256m", "-Xmx" + max_heap, "-cp", os.pathsep.join(map(str, paths)),
             "org.dynamisengine.nn.bench.ExactTierGate", str(fixtures), str(result), str(dumps)])


def check_twin(result, returncode, log, policies=POLICIES):
    """Return the exact tier's summary rows from ExactTierGate's result file; raise ValueError when it is missing, is
    inconsistent with the gate's exit status, lacks a policy's trajectory, or any trajectory fails."""
    if not Path(result).is_file():
        raise ValueError(f"exact: the twin gate wrote no result ({result}; exit status {returncode}): it did not run or "
                         f"failed before deciding; see {log}. A missing result never passes.")
    document = json.loads(Path(result).read_text())
    if document.get("schema") != 1 or document.get("gate") != TIERS["exact"]["gate"]:
        raise ValueError(f"exact: {result} is not an exact-tier twin gate result")
    if returncode != (0 if document["passed"] else 1):
        raise ValueError(f"exact: the twin gate's exit status {returncode} contradicts its result passed={document['passed']}")
    by_policy = {}
    for item in document["results"]:
        if item["policy"] in by_policy:
            raise ValueError(f"exact/{item['policy']}: more than one trajectory")
        by_policy[item["policy"]] = item
    rows = []
    for policy in policies:
        item = by_policy.get(policy)
        if item is None:
            raise ValueError(f"exact/{policy}: the twin gate has no trajectory for this policy (its GPU run failed?); see {log}")
        if not item["passed"]:
            difference = item["first_difference"]
            detail = "" if difference is None else (f"first differing row {difference['row']}: {difference['differing_logits']} logits, "
                                                    f"max |diff| {difference['max_abs']:.6g}, first at logit {difference['first_logit']}")
            gap = f"; {item['silu_gap_inputs']} SiLU inputs in the documented subnormal gap" if item["silu_gap_inputs"] else ""
            raise ValueError(f"exact/{policy}: the twin byte gate failed ({item['identical_rows']} / {item['rows']} rows identical): "
                             + "; ".join(filter(None, [detail, *item["route_failures"], *item["greedy_failures"]])) + gap)
        if item["rows"] != EXACT_ROWS or item["identical_rows"] != EXACT_ROWS or item["prompt_tokens"] != 512 or item["decodes"] != EXACT_ROWS - 1:
            raise ValueError(f"exact/{policy}: expected the 512-token case's {EXACT_ROWS} rows, all identical: {item['identical_rows']} / {item['rows']}")
        if item["dynamisgpu_reproducible"] is not True or item["gguf_sha256"] != GGUF_SHA256:
            raise ValueError(f"exact/{policy}: the trajectory ran outside reproducible mode or on other weights")
        replay = None
        if policy.endswith("-replay"):
            # C2.4 bakes the key count into a recorded step, so the exact tier records every decode step afresh and covers no
            # replay; real replay (one recording per page domain, replayed) is the throughput tier's coverage.
            if not item["recordings"] == item["replay_runs"] == EXACT_ROWS - 1:
                raise ValueError(f"exact/{policy}: expected a fresh recording per decode step: {item['recordings']} for {item['replay_runs']}")
            replay = "re-recorded every step (C2.4 bakes the key count); no replay coverage, see the throughput tier"
        rows.append({"tier": "exact", "policy": policy, "passed": True, "gate": TIERS["exact"]["gate"], "replay": replay,
                     "compared_logits": EXACT_ROWS * 49152, "identical_rows": item["identical_rows"], "rows": item["rows"],
                     "device": item["device"], "c24_kernels": item["c24_kernels"], "routes": item["routes"],
                     "lowest_silu_input": item["lowest_silu_input"], "silu_gap_inputs": item["silu_gap_inputs"],
                     "greedy_ids_equal_declared_reference": item["gpu_ids_equal_reference_ids"],
                     "recordings": item["recordings"], "replay_runs": item["replay_runs"], "dynamisgpu_reproducible": True})
    return rows


def compare_logits(reference, result):
    """ExpressoInference scripts/checkpoint.py:26-37 (compare), unchanged in substance: errors, RMS, KL(reference || result)
    in nats, top-1 and top-10 agreement, and its gate."""
    err = [float(y) - x for x, y in zip(reference, result, strict=True)]
    rms = math.sqrt(math.fsum(x * x for x in err) / len(err))
    ma, mb = max(reference), max(result)
    lza = ma + math.log(math.fsum(math.exp(x - ma) for x in reference))
    lzb = mb + math.log(math.fsum(math.exp(x - mb) for x in result))
    kl = math.fsum(math.exp(x - lza) * (x - y + lzb - lza) for x, y in zip(reference, result, strict=True))
    ta = sorted(range(len(reference)), key=reference.__getitem__, reverse=True)[:10]
    tb = sorted(range(len(result)), key=result.__getitem__, reverse=True)[:10]
    ab = max(map(abs, err))
    t = TORCH_TOLERANCE
    return dict(max_abs=ab, rms=rms, kl_nats=kl, top1_match=ta[0] == tb[0], top10_overlap=len(set(ta) & set(tb)),
                passed=ab <= t["max_abs"] and rms <= t["rms"] and kl <= t["kl_nats"] and ta[0] in tb[:t["top"]] and tb[0] in ta[:t["top"]])


def rows_f32(path, vocabulary=49152):
    values = array("f")
    values.frombytes(Path(path).read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    if len(values) % vocabulary:
        raise ValueError(f"{path} does not hold whole rows of {vocabulary}")
    return [values[i:i + vocabulary] for i in range(0, len(values), vocabulary)]


def torch_tolerance(fixtures, trajectory):
    """The exact tier's paged-fp16 trajectory (ExactTierTrajectory: NAME.json, NAME.f32) against the throughput tier's
    torch FP32 reference rows, per step, under ExpressoInference's llama.cpp thresholds. The two decode the same ids, or
    the rows would not be comparable: a step where the GPU fed another id ends the comparison and fails it."""
    reference = json.loads((fixtures / TIERS["throughput"]["reference"]).read_text())
    case = next(c for c in reference["cases"] if c["prompt_tokens"] == 512)
    metadata = json.loads(Path(trajectory).with_suffix(".json").read_text())
    table = rows_f32(fixtures / "fp32-attention" / reference["reference"]["logits_file"], metadata["vocabulary"])
    gpu = rows_f32(Path(trajectory).with_suffix(".f32"), metadata["vocabulary"])
    if metadata["prompt"] != case["ids"] or len(gpu) != EXACT_ROWS:
        raise ValueError("exact: the trajectory is not the 512-token case of the torch reference")
    steps, aligned = [], True
    for step, row in enumerate(gpu):
        result = compare_logits(table[case["rows"][step]], row)
        result["step"] = step
        steps.append(result)
        if step < len(metadata["fed"]) and metadata["fed"][step] != case["generated_ids"][step]:
            aligned = False
            break
    passed = aligned and all(s["passed"] for s in steps)
    return {"reference": TIERS["throughput"]["reference"], "thresholds": TORCH_TOLERANCE,
            "source": "ExpressoInference scripts/checkpoint.py:26-37 (compare)", "passed": passed, "aligned_steps": len(steps),
            "top1_agreement": sum(s["top1_match"] for s in steps), "worst_kl_nats": max(s["kl_nats"] for s in steps),
            "worst_max_abs": max(s["max_abs"] for s in steps), "worst_rms": max(s["rms"] for s in steps),
            "min_top10_overlap": min(s["top10_overlap"] for s in steps), "steps": steps}


def check(tier, policy, report):
    """Return the summary row for one worker report; raise ValueError when it does not meet its tier's gate."""
    fixed = policy == FIXED_POLICY
    if fixed and tier != "throughput":
        raise ValueError(f"{tier}/{policy}: fixed FP32 KV is checked only with the throughput tier")
    if tier != "throughput":
        raise ValueError(f"{tier}/{policy}: the exact tier's gate is the twin (check_twin), not a reference worker report")
    settings = dict(TIERS[tier], **FIXED) if fixed else TIERS[tier]
    if (report["provider"], report["policy"], report["phase"]) != (PROVIDER, policy, "diagnostics"):
        raise ValueError(f"{tier}/{policy}: unexpected worker identity")
    if report["dynamisgpu_reproducible"] or report["acceptance_tier"] != tier:
        raise ValueError(f"{tier}/{policy}: worker ran another tier")
    if report["acceptance_gate"] != settings["gate"] or report["reference_precision_matched"] != settings["precision_matched"]:
        raise ValueError(f"{tier}/{policy}: worker applied another gate or reference")
    if report["reference_metadata_sha256"] != settings["reference_sha256"] or report["weight_sha256"] != GGUF_SHA256:
        raise ValueError(f"{tier}/{policy}: reference or weights differ from the pinned fixtures")
    if len(report["cases"]) != 1 or report["cases"][0]["prompt_tokens"] != 512:
        raise ValueError(f"{tier}/{policy}: expected the single 512-token case")
    correctness = report["cases"][0]["correctness"]
    if not correctness["passed"] or not correctness["greedy_ids_match"] or correctness["compared_logits"] != COMPARED_LOGITS:
        raise ValueError(f"{tier}/{policy}: correctness was not established over every logit")
    if not correctness["maximum_absolute_error"] <= settings["bound"]:
        raise ValueError(f"{tier}/{policy}: maximum absolute error exceeds the documented bound")
    labels = attention_labels(report)
    if fixed and labels:
        raise ValueError(f"{tier}/{policy}: fixed FP32 KV must not run a fused attention kernel: {labels}")
    # Prefill selects the probability precision: the matrix kernel rounds P to FP16; the portable kernel keeps FP32.
    if not fixed and not labels.get(MATRIX_PREFILL):
        raise ValueError(f"{tier}/{policy}: expected the SIMD-group matrix (FP16 P) prefill: {labels}")
    case = report["cases"][0]
    replay = None
    if policy.endswith("-replay"):
        if not 0 < case["recordings"] < case["replay_runs"]:
            raise ValueError(f"{tier}/{policy}: expected recordings replayed: {case['recordings']} for {case['replay_runs']}")
        replay = "recorded per page domain and replayed"
    return {"replay": replay, "tier": tier, "policy": policy, "passed": True, "gate": report["acceptance_gate"],
            "reference_metadata_sha256": report["reference_metadata_sha256"],
            "reference_logits_sha256": report["reference_logits_sha256"], "precision_matched_reference": False,
            "dynamisgpu_reproducible": report["dynamisgpu_reproducible"], "compared_logits": correctness["compared_logits"],
            "greedy_ids_match": correctness["greedy_ids_match"], "maximum_absolute_error": correctness["maximum_absolute_error"],
            "maximum_absolute_bound": correctness["maximum_absolute_bound"], "rms_error": correctness["rms_error"],
            "relative_gate_violations": correctness["relative_gate_violations"],
            "first_relative_gate_violation": correctness["first_relative_gate_violation"],
            "fp32_gate_violations": correctness["fp32_gate_violations"], "attention_dispatches": labels,
            "recordings": report["cases"][0]["recordings"], "replay_runs": report["cases"][0]["replay_runs"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", type=Path, default=os.environ.get("NNJAVA_Q4_LONG_FIXTURES"),
                        help="Directory with smollm2-135m/, fp32-attention/ and exact-tier/ (or NNJAVA_Q4_LONG_FIXTURES)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
    parser.add_argument("--tiers", default="throughput,exact")
    parser.add_argument("--max-heap", default="4g")
    parser.add_argument("--worker-timeout-seconds", type=int, default=900)
    args = parser.parse_args()
    portable_evidence_on_exit(args.output)  # committed evidence carries ~, not the local home path
    tiers = args.tiers.split(",")
    if args.fixtures is None or not tiers or any(t not in TIERS for t in tiers) or len(set(tiers)) != len(tiers):
        parser.error("Supply --fixtures and unique tiers from: " + ", ".join(TIERS))
    fixtures = args.fixtures.resolve()
    for tier in tiers:
        if digest(fixtures / TIERS[tier]["reference"]) != TIERS[tier]["reference_sha256"]:
            parser.error(f"{tier} reference differs from its pinned SHA-256")
    if digest(fixtures / "fp32-attention/model.gguf") != GGUF_SHA256:
        parser.error("GGUF differs from its pinned SHA-256")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory; existing evidence is never overwritten")
    paths = classpath(args.repository, "metal-q4-paged")
    twin_paths = twin_classpath(paths) if "exact" in tiers else None
    twin_classes = twin_digest() if "exact" in tiers else None
    artifacts = {str(p): digest(p) for p in paths}
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    rows, failures = [], []
    with lock_for_variants(["metal-q4-paged"]):
        for tier, policy in runs(tiers):
            output = (args.output / f"{tier}-{policy}.json").resolve()
            print(f"Running {tier} tier, {policy}", flush=True)
            with output.with_suffix(".log").open("w") as log:
                result = subprocess.run(command(tier, policy, fixtures, output, paths, args.max_heap), cwd=ROOT,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=args.worker_timeout_seconds)
            try:
                if result.returncode != 0:
                    raise ValueError(f"{tier}/{policy}: worker exited {result.returncode}; see {output.with_suffix('.log')}")
                rows.append(check(tier, policy, json.loads(output.read_text())))
            except ValueError as error:
                failures.append(str(error))
                rows.append({"tier": tier, "policy": policy, "passed": False, "failure": str(error)})
        tolerance = None
        if "exact" in tiers:
            # The exact tier: the GPU trajectory per policy, then the twin gate over both; its result file decides.
            dumps = (args.output / "exact-tier-dumps").resolve()
            for policy in POLICIES:
                log = (args.output / f"exact-{policy}-gpu.log").resolve()
                print(f"Running exact tier, {policy}: GPU trajectory", flush=True)
                with log.open("w") as stream:
                    result = subprocess.run(twin_command(policy, fixtures, dumps, twin_paths, args.max_heap), cwd=ROOT,
                                            stdout=stream, stderr=subprocess.STDOUT, timeout=args.worker_timeout_seconds)
                if result.returncode != 0:
                    failures.append(f"exact/{policy}: the GPU trajectory exited {result.returncode}; see {log}")
            gate_result, gate_log = (args.output / TWIN_RESULT).resolve(), (args.output / "exact-tier-gate.log").resolve()
            print("Running exact tier: twin gate", flush=True)
            returncode = None
            if dumps.is_dir():
                with gate_log.open("w") as stream:
                    returncode = subprocess.run(gate_command(fixtures, gate_result, dumps, twin_paths, args.max_heap), cwd=ROOT,
                                                stdout=stream, stderr=subprocess.STDOUT, timeout=args.worker_timeout_seconds).returncode
            try:
                rows.extend(check_twin(gate_result, returncode, gate_log))
            except ValueError as error:
                failures.append(str(error))
                rows.append({"tier": "exact", "policy": ",".join(POLICIES), "passed": False, "failure": str(error)})
            trajectory = dumps / "metal-prompt0512.json"
            if trajectory.is_file():
                tolerance = torch_tolerance(fixtures, trajectory)
                if not tolerance["passed"]:
                    worst = next((s for s in tolerance["steps"] if not s["passed"]), tolerance["steps"][-1])
                    failures.append(f"exact: torch FP32 tolerance failed at step {worst['step']} (aligned steps {tolerance['aligned_steps']}): "
                                    f"max abs {worst['max_abs']:.4g}, rms {worst['rms']:.4g}, KL {worst['kl_nats']:.3g} nats, top-1 match {worst['top1_match']}")
            else:
                failures.append("exact: no paged-fp16 trajectory for the torch FP32 tolerance check")
    if {str(p): digest(p) for p in paths} != artifacts or ("exact" in tiers and twin_digest() != twin_classes):
        failures.append("A worker artifact changed during the run")
    summary = {"schema": 1, "gate": "Q4-FP16-LONG", "configurations": ["metal-q4-paged"] + (["metal-q4-fixed"] if "throughput" in tiers else []),
               "source_commit": source, "working_tree_dirty": dirty,
               "classpath_sha256": artifacts, "twin_classes_sha256": twin_classes, "fixtures": str(fixtures),
               "exact_tier_gate": TWIN_RESULT if "exact" in tiers else None, "torch_tolerance": tolerance,
               "passed": not failures, "failures": failures, "results": rows}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in rows:
        if not row["passed"]:
            print(f"{row['tier']:10} {row['policy']:18} FAILED: {row['failure']}")
        elif row["tier"] == "exact":
            print(f"{row['tier']:10} {row['policy']:18} passed: {row['identical_rows']} / {row['rows']} rows byte-identical to the CPU twin, "
                  f"lowest SiLU input {row['lowest_silu_input']:.3f}, gap inputs {row['silu_gap_inputs']}")
        else:
            print(f"{row['tier']:10} {row['policy']:18} passed: max abs {row['maximum_absolute_error']:.6f}, "
                  f"relative-gate violations {row['relative_gate_violations']}, attention {sorted(row['attention_dispatches'])}")
    if tolerance is not None:
        print(f"exact      torch FP32 tolerance {'passed' if tolerance['passed'] else 'FAILED'}: top-1 {tolerance['top1_agreement']} / "
              f"{tolerance['aligned_steps']}, worst KL {tolerance['worst_kl_nats']:.3g} nats, worst max abs {tolerance['worst_max_abs']:.4g}")
    for failure in failures:
        print("FAILURE:", failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
