#!/usr/bin/env python3
"""Generate labelled CPU precision diagnostics without replacing NNJava's FP32 acceptance oracle."""
import argparse
import json
import os
from pathlib import Path

from fetch_smollm2 import sha256, verify
from reference_environment import validate_versions

POLICIES = ("fp16-qkv", "fp32-q-fp16-kv")


def rounded_attention(original, policy):
    """Round cache K/V at their storage boundary; optionally round Q at the attention boundary."""
    if policy not in POLICIES:
        raise ValueError("Unknown diagnostic attention policy")

    def attend(module, query, key, value, *args, **kwargs):
        query = query.half().float() if policy == "fp16-qkv" else query
        return original(module, query, key.half().float(), value.half().float(), *args, **kwargs)

    return attend


def compare_prefixes(baseline, diagnostic, original_rows, policy_rows, np):
    """Compare teacher-forced shared prefixes; exclude rows after trajectories first diverge."""
    if baseline["model"] != diagnostic["model"] or baseline["revision"] != diagnostic["revision"] or baseline["files"] != diagnostic["files"]:
        raise ValueError("Reference identities differ")
    if baseline["weights"] != diagnostic["weights"] or baseline["new_tokens"] != diagnostic["new_tokens"]:
        raise ValueError("Quantized weights or generation budgets differ")
    if len(baseline["cases"]) != len(diagnostic["cases"]):
        raise ValueError("Reference case counts differ")
    result = []
    for base, changed in zip(baseline["cases"], diagnostic["cases"]):
        if base["ids"] != changed["ids"] or base["prompt_tokens"] != changed["prompt_tokens"]:
            raise ValueError("Diagnostic prompts differ")
        steps = []
        for step, (left, right) in enumerate(zip(base["rows"], changed["rows"])):
            expected, actual = original_rows[left], policy_rows[right]
            if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                raise ValueError("Nonfinite reference output")
            error = np.abs(actual.astype(np.float64) - expected)
            allowed = .03 + .003 * np.abs(expected.astype(np.float64))
            bad = np.flatnonzero(error > allowed)
            first = None if not len(bad) else {"logit": int(bad[0]), "expected": float(expected[bad[0]]),
                                               "actual": float(actual[bad[0]]), "error": float(error[bad[0]]), "allowed": float(allowed[bad[0]])}
            steps.append({"step": step, "violations": int(len(bad)), "maximum_absolute_error": float(error.max()), "first_violation": first})
            # This row has identical history; subsequent rows do not once selected IDs differ.
            if base["generated_ids"][step] != changed["generated_ids"][step]:
                break
        result.append({"prompt_tokens": base["prompt_tokens"], "compared_prefix_rows": len(steps),
                       "greedy_ids_match": base["generated_ids"] == changed["generated_ids"],
                       "compared_logits": len(steps) * original_rows.shape[1],
                       "violations": sum(s["violations"] for s in steps),
                       "maximum_absolute_error": max(s["maximum_absolute_error"] for s in steps), "steps": steps})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="Original FP32-attention quantized benchmark reference")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--attention-inputs", required=True, choices=POLICIES)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory; existing evidence is never overwritten")
    baseline = json.loads(args.reference.read_text())
    if baseline.get("diagnostic_only") or baseline["reference"].get("attention_inputs", "fp32") != "fp32":
        parser.error("Use the original FP32 acceptance reference as the comparison baseline")
    lengths = [case["prompt_tokens"] for case in baseline["cases"]]
    if (baseline.get("weights", {}).get("format") != "gguf-q4_0" or not lengths
            or len(set(lengths)) != len(lengths) or min(lengths) < 1 or baseline["new_tokens"] < 2):
        parser.error("Expected a quantized reference with unique positive prompt lengths and a valid generation budget")
    manifest = verify(args.model)
    if any(baseline[key] != manifest[key] for key in ("model", "revision", "files")):
        parser.error("Baseline differs from pinned model assets")
    versions = validate_versions()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(args.output / ".reference-cache"))
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import LlamaForCausalLM
    from transformers.models.llama import modeling_llama
    import generate_benchmark_reference as benchmark
    import generate_gguf_fixture as fixture
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    provenance = baseline["reference"]
    payload = args.reference.parent / "benchmark-logits.f32"
    if provenance["logits_file"] != payload.name or sha256(payload) != provenance["logits_sha256"]:
        parser.error("Baseline logit payload differs from its hash")
    model = LlamaForCausalLM.from_pretrained(str(args.model), local_files_only=True, dtype=torch.float32, attn_implementation="eager").cpu().eval()
    writer, attention = benchmark.write_reference, modeling_llama.eager_attention_forward

    def write_diagnostic(*arguments, **kwargs):
        try:
            modeling_llama.eager_attention_forward = rounded_attention(attention, args.attention_inputs)
            writer(*arguments, **kwargs)
        finally:
            modeling_llama.eager_attention_forward = attention
        path = args.output / "benchmark-reference.json"
        document = json.loads(path.read_text())
        document["diagnostic_only"] = True
        document["diagnostic_generator_sha256"] = sha256(Path(__file__))
        document["reference"]["attention_inputs"] = args.attention_inputs
        document["reference"]["probabilities"] = "fp32"
        document["comparison_baseline_sha256"] = sha256(args.reference)
        path.write_text(json.dumps(document, indent=2) + "\n")

    try:
        benchmark.write_reference = write_diagnostic
        fixture.export(model, args.output, "q4", versions, np, torch,
                       Tokenizer.from_file(str(args.model / "tokenizer.json")), manifest,
                       [case["prompt_tokens"] for case in baseline["cases"]], baseline["new_tokens"])
    finally:
        benchmark.write_reference = writer
        modeling_llama.eager_attention_forward = attention
    reference_path = args.output / "benchmark-reference.json"
    diagnostic = json.loads(reference_path.read_text())
    width = provenance["vocabulary_size"]
    original_rows = np.fromfile(payload, dtype="<f4").reshape(provenance["rows"], width)
    policy_payload = args.output / "benchmark-logits.f32"
    policy_rows = np.fromfile(policy_payload, dtype="<f4").reshape(diagnostic["reference"]["rows"], width)
    result = {"schema": 1, "diagnostic_only": True, "attention_inputs": args.attention_inputs,
              "absolute_gate": .03, "relative_gate": .003, "baseline_sha256": sha256(args.reference),
              "diagnostic_reference_sha256": sha256(reference_path), "cases": compare_prefixes(baseline, diagnostic, original_rows, policy_rows, np)}
    (args.output / "precision-drift.json").write_text(json.dumps(result, indent=2) + "\n")
    reference_path.rename(args.output / "precision-reference.json")
    print("Diagnostic only; original FP32 acceptance requirements remain unchanged", flush=True)


if __name__ == "__main__":
    main()
