#!/usr/bin/env python3
"""Check NNJava's final real-model LoRA logits and unclipped gradients with pinned FP32 PyTorch. Verification only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from reference_environment import validate_versions


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Existing verification evidence is never overwritten")
    versions = validate_versions()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1)
    prepared = json.loads(args.prepared.read_text())
    report = json.loads((args.reference_dir / "report.json").read_text())
    if report["phase"] not in ("reference", "initial-reference") or report["prepared_sha256"] != digest(args.prepared) or report["accepted"] is not True:
        raise ValueError("Missing accepted ordinary CPU reference for this preparation")
    for name, expected in prepared["manifest"]["files"].items():
        if digest(args.model_dir / name) != expected:
            raise ValueError("Model asset mismatch: " + name)
    exports = report["qualification"]["independent_export"]

    def tensors(description):
        name = description["file"]
        if Path(name).name != name or digest(args.reference_dir / name) != description["sha256"]:
            raise ValueError("Reference float payload mismatch")
        raw = np.fromfile(args.reference_dir / name, dtype="<f4")
        result = {}
        end = 0
        for key, item in sorted(description["tensors"].items()):
            shape = tuple(item["shape"])
            if item["offset"] != end or item["offset"] % 4 or math.prod(shape) != item["elements"]:
                raise ValueError("Invalid float payload descriptor")
            end += item["elements"] * 4
            if end > raw.nbytes:
                raise ValueError("Truncated float payload")
            result[key] = raw[item["offset"] // 4:end // 4].reshape(shape)
        if end != raw.nbytes:
            raise ValueError("Trailing float payload")
        return result

    weights, gradients = tensors(exports["adapters"]), tensors(exports["gradients"])
    expected_logits = tensors(exports["logits"])["logits"]
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    model.requires_grad_(False)
    class Adapter(torch.nn.Module):
        def __init__(self, base, down, up):
            super().__init__()
            self.base = base
            self.down = torch.nn.Parameter(torch.from_numpy(down.copy()))
            self.up = torch.nn.Parameter(torch.from_numpy(up.copy()))
        def forward(self, inputs):
            return self.base(inputs) + F.linear(F.linear(inputs, self.down), self.up) * (prepared["alpha"] / prepared["rank"])
    adapters = {}
    for name in weights:
        if not name.endswith(".lora.down"):
            continue
        path = name.removesuffix(".lora.down")
        block, _, projection = path.split(".")
        layer = model.model.layers[int(block.removeprefix("block"))].self_attn
        attribute = {"query": "q_proj", "value": "v_proj"}[projection]
        adapter = Adapter(getattr(layer, attribute), weights[name], weights[path + ".lora.up"])
        setattr(layer, attribute, adapter)
        adapters[path] = adapter
    model.eval()  # The exported mathematical check disables dropout; training uses its configured streams.
    example = prepared["data"]["train"][0]
    p, r = example["prompt_ids"], example["response_ids"]
    tokens = p + r
    pairs, length = len(tokens) - 1, prepared["sequence"]
    input_ids = torch.tensor([tokens[:-1] + [prepared["data"]["padding"]] * (length - pairs)], dtype=torch.long)
    labels = torch.tensor([[tokens[i + 1] if i + 1 >= len(p) else -100 for i in range(pairs)] + [-100] * (length - pairs)], dtype=torch.long)
    positions = torch.tensor([list(range(pairs)) + [0] * (length - pairs)], dtype=torch.long)
    mask = torch.full((1, 1, length, length), -torch.inf, dtype=torch.float32)
    for q in range(length):
        if q < pairs:
            mask[0, 0, q, :q + 1] = 0
        else:
            mask[0, 0, q, q] = 0
    logits = model(input_ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    if prepared.get("selected_targets", False):
        indices = torch.nonzero(labels.reshape(-1) != -100, as_tuple=False).reshape(-1)
        if exports.get("selected_indices") != indices.tolist():
            raise ValueError("Exported selection differs from original-token response mask")
        logits = logits.reshape(-1, logits.shape[-1]).index_select(0, indices)
        labels = labels.reshape(-1).index_select(0, indices)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
    loss.backward()
    loss_value = float(loss.detach())
    if abs(loss_value - exports["loss"]) > .003 + .0003 * abs(exports["loss"]):
        raise ValueError("Independent cross-entropy gate failed")
    actual_logits = logits.detach().numpy()
    error = np.abs(actual_logits.astype(np.float64) - expected_logits)
    if actual_logits.shape != expected_logits.shape or not np.isfinite(actual_logits).all() or np.any(error > .003 + .0003 * np.abs(expected_logits)):
        raise ValueError("Real-model independent logit gate failed")
    maximum, relative_max, cosine_min, count = 0.0, 0.0, 1.0, 0
    for path, adapter in adapters.items():
        for factor in ("down", "up"):
            expected = gradients[path + ".lora." + factor].astype(np.float64)
            actual = getattr(adapter, factor).grad.detach().numpy().astype(np.float64)
            difference = actual - expected
            maximum = max(maximum, float(np.max(np.abs(difference)))); count += expected.size
            if not np.isfinite(actual).all() or np.any(np.abs(difference) > 3e-4 * np.maximum(1, np.abs(expected))):
                raise ValueError("Independent gradient absolute gate failed: " + path)
            norm = np.linalg.norm(expected)
            if norm > 1e-10:
                relative = np.linalg.norm(difference) / norm
                cosine = np.sum(expected * actual) / (norm * np.linalg.norm(actual))
                relative_max = max(relative_max, float(relative)); cosine_min = min(cosine_min, float(cosine))
                if not np.isfinite(cosine) or relative > .01 or cosine < .9999:
                    raise ValueError(f"Independent gradient direction/L2 gate failed: {path}: {relative}, {cosine}")
    result = {"schema": 1, "passed": True, "verification_only": True, "versions": versions,
              "prepared_sha256": digest(args.prepared), "cpu_reference_report_sha256": digest(args.reference_dir / "report.json"),
              "model": prepared["manifest"], "dtype": "float32", "device": "cpu", "attention": "eager", "dropout": "disabled for this mathematical comparison",
              "logits_compared": int(error.size), "maximum_logit_absolute_error": float(error.max()), "cross_entropy": loss_value,
              "adapter_gradient_values_compared": count, "maximum_gradient_absolute_error": maximum,
              "maximum_gradient_relative_l2": relative_max, "minimum_gradient_cosine": cosine_min,
              "gates": {"logits": ".003 + .0003 * abs(reference)", "gradient_absolute": "3e-4 * max(1,abs(reference))", "gradient_relative_l2": .01, "gradient_cosine": .9999},
              "selected_targets": prepared.get("selected_targets", False), "stage": "initial" if report["phase"] == "initial-reference" else "final",
              "scope": "Independent evaluation-mode VJP at the declared checkpoint; optimizer/dropout/resume checked separately by the Java workflow. No PyTorch operational dependency."}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "maximum_logit_absolute_error", "maximum_gradient_relative_l2", "minimum_gradient_cosine")}))


if __name__ == "__main__":
    main()
