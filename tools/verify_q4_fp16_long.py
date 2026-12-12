#!/usr/bin/env python3
"""Run the per-tier Q4-FP16-LONG acceptance on Metal: correctness only, no timing.

SmolLM2-135M Q4_0, 512 prompt tokens and 40 greedy tokens, paged FP16 KV, ordinary and recorded decode.

- Throughput tier: default DynamisGPU kernels against the original FP32-attention CPU oracle. Greedy IDs equal and
  maximum absolute logit error <= 0.050; violations of 0.03 + 0.003 * |reference| are recorded, not fatal.
- Exact tier: DynamisGPU reproducible mode (-Ddynamisgpu.reproducible=true) against the declared precision-matched
  CPU reference (FP16 Q/K/V, FP32 probabilities). Greedy IDs equal and zero violations of 0.03 + 0.003 * |reference|.
- metal-q4-fixed (run with the throughput tier): default kernels with fixed FP32 KV against the same FP32-attention
  oracle. Greedy IDs equal and maximum absolute logit error <= 0.048; relative-gate violations are recorded
  (docs/q4-fixed-fp32-kv-2026-12-09.md). Attention runs as generic matrix products, so no fused attention kernel may run.

The gates themselves live in the Java worker (InferenceBenchmark); this tool pins the reference identities, runs each
tier in a fresh JVM, confirms from native dispatch labels which attention kernel ran, and writes summary.json.
See docs/q4-fp16-long-tiers-2026-12-08.md for the fixtures and how to regenerate them, and
docs/q4-fixed-fp32-kv-2026-12-09.md for how both bounds are derived from the spread across summation orders.
"""
import argparse
import hashlib
import json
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
    "exact": {"reference": "exact-tier/exact-tier-reference.json",
              "reference_sha256": "887064339cfc44aff63aba3d80d076343092b50a60e4f99833dbf98a56cc05ad",
              "jvm": ["-Ddynamisgpu.reproducible=true"], "gate": "exact-q4-paged-precision-matched",
              "precision_matched": True, "bound": None},
}
# metal-q4-fixed: the same Q4_0 weights with fixed FP32 KV, checked against the throughput oracle (2026-12-09).
FIXED_POLICY = "fp32"
FIXED = {"gate": "throughput-q4-fixed-bound", "bound": .048}
MATRIX_PREFILL = "dispatch_label:attention.flash.simdgroup"
# The exact tier decodes with contract v2 C2.4 (DynamisMLKernels DecodeAttention), as ExpressoInference's fast exact mode.
C24_DECODE = "dispatch_label:attention.decode.v2"
PORTABLE_PREFILL = "dispatch_label:attention.flash"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(tier, policy, fixtures, output, paths, max_heap):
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
    """The (tier, policy) pairs to run: both paged policies per tier, plus metal-q4-fixed with the throughput tier."""
    pairs = [(tier, policy) for tier in tiers for policy in POLICIES]
    return pairs + [("throughput", FIXED_POLICY)] if "throughput" in tiers else pairs


def check(tier, policy, report):
    """Return the summary row for one worker report; raise ValueError when it does not meet its tier's gate."""
    fixed = policy == FIXED_POLICY
    if fixed and tier != "throughput":
        raise ValueError(f"{tier}/{policy}: fixed FP32 KV is checked only with the throughput tier")
    settings = dict(TIERS[tier], **FIXED) if fixed else TIERS[tier]
    if (report["provider"], report["policy"], report["phase"]) != (PROVIDER, policy, "diagnostics"):
        raise ValueError(f"{tier}/{policy}: unexpected worker identity")
    if report["dynamisgpu_reproducible"] != (tier == "exact") or report["acceptance_tier"] != tier:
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
    if settings["bound"] is None and correctness["relative_gate_violations"] != 0:
        raise ValueError(f"{tier}/{policy}: strict gate has violations")
    if settings["bound"] is not None and not correctness["maximum_absolute_error"] <= settings["bound"]:
        raise ValueError(f"{tier}/{policy}: maximum absolute error exceeds the documented bound")
    labels = attention_labels(report)
    if fixed and labels:
        raise ValueError(f"{tier}/{policy}: fixed FP32 KV must not run a fused attention kernel: {labels}")
    # Prefill selects the probability precision: the matrix kernel rounds P to FP16; the portable kernel keeps FP32.
    if tier == "throughput" and not fixed and not labels.get(MATRIX_PREFILL):
        raise ValueError(f"{tier}/{policy}: expected the SIMD-group matrix (FP16 P) prefill: {labels}")
    if tier == "exact" and (not labels.get(PORTABLE_PREFILL) or any(key.endswith(".simdgroup") for key in labels)):
        raise ValueError(f"{tier}/{policy}: expected only portable (FP32 P) attention: {labels}")
    if tier == "exact" and (not labels.get(C24_DECODE) or labels.get("dispatch_label:attention.decode")):
        raise ValueError(f"{tier}/{policy}: expected C2.4 decode attention only: {labels}")
    case = report["cases"][0]
    replay = None
    if policy.endswith("-replay"):
        # C2.4 bakes the key count into a recorded step, so the exact tier records every decode step afresh and covers no
        # replay; real replay (one recording per page domain, replayed) is the throughput tier's coverage.
        if tier == "exact":
            if case["recordings"] != case["replay_runs"]:
                raise ValueError(f"{tier}/{policy}: expected a fresh recording per decode step: {case['recordings']} for {case['replay_runs']}")
            replay = "re-recorded every step (C2.4 bakes the key count); no replay coverage, see the throughput tier"
        else:
            if not 0 < case["recordings"] < case["replay_runs"]:
                raise ValueError(f"{tier}/{policy}: expected recordings replayed: {case['recordings']} for {case['replay_runs']}")
            replay = "recorded per page domain and replayed"
    return {"replay": replay, "tier": tier, "policy": policy, "passed": True, "gate": report["acceptance_gate"],
            "reference_metadata_sha256": report["reference_metadata_sha256"],
            "reference_logits_sha256": report["reference_logits_sha256"], "precision_matched_reference": settings["precision_matched"],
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
    if {str(p): digest(p) for p in paths} != artifacts:
        failures.append("A worker artifact changed during the run")
    summary = {"schema": 1, "gate": "Q4-FP16-LONG", "configurations": ["metal-q4-paged"] + (["metal-q4-fixed"] if "throughput" in tiers else []),
               "source_commit": source, "working_tree_dirty": dirty,
               "classpath_sha256": artifacts, "fixtures": str(fixtures), "passed": not failures, "failures": failures, "results": rows}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in rows:
        if row["passed"]:
            print(f"{row['tier']:10} {row['policy']:18} passed: max abs {row['maximum_absolute_error']:.6f}, "
                  f"relative-gate violations {row['relative_gate_violations']}, attention {sorted(row['attention_dispatches'])}")
        else:
            print(f"{row['tier']:10} {row['policy']:18} FAILED: {row['failure']}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
