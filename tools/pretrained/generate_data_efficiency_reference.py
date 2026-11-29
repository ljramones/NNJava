#!/usr/bin/env python3
"""Independently check packed/bucketed decoder logits and full gradients; verification only."""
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
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Existing evidence is never overwritten")
    versions = validate_versions()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.set_num_threads(1)
    prepared = json.loads(args.prepared.read_text())
    directory = args.prepared.parent

    def tensors(base, description):
        name = description["file"]
        if Path(name).name != name or digest(base / name) != description["sha256"]:
            raise ValueError("Reference float payload mismatch")
        raw = np.fromfile(base / name, dtype="<f4")
        result, end = {}, 0
        for key, item in sorted(description["tensors"].items()):
            shape = tuple(item["shape"])
            if (item["offset"] != end or item["offset"] % 4 or math.prod(shape) != item["elements"]
                    or any(type(d) is not int or d <= 0 for d in shape)):
                raise ValueError("Invalid float payload descriptor")
            end += item["elements"] * 4
            if end > raw.nbytes:
                raise ValueError("Truncated float payload")
            result[key] = raw[item["offset"] // 4:end // 4].reshape(shape)
        if end != raw.nbytes or not np.isfinite(raw).all():
            raise ValueError("Trailing/nonfinite float payload")
        return result

    spec = prepared["model"]
    config = LlamaConfig(vocab_size=prepared["vocabulary"], hidden_size=spec["width"], intermediate_size=spec["hidden"],
                         num_hidden_layers=spec["blocks"], num_attention_heads=spec["query_heads"],
                         num_key_value_heads=spec["key_value_heads"], max_position_embeddings=prepared["sequence"],
                         rms_norm_eps=spec["epsilon"], hidden_act="silu", attention_bias=False, mlp_bias=False,
                         attention_dropout=0.0, tie_word_embeddings=True,
                         rope_parameters={"rope_type": "default", "rope_theta": float(spec["rotary_base"])})
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(dtype=torch.float32, device="cpu")
    model.tie_weights()
    weights = tensors(directory, prepared["initial_weights"])

    def parameter(name):
        if name == "embedding.weight":
            return model.model.embed_tokens.weight
        if name == "finalNorm.weight":
            return model.model.norm.weight
        block, component, *rest = name.split(".")
        layer = model.model.layers[int(block.removeprefix("block"))]
        if component == "attentionNorm":
            return layer.input_layernorm.weight
        if component == "feedForwardNorm":
            return layer.post_attention_layernorm.weight
        projection = rest[0]
        if component == "attention":
            return getattr(layer.self_attn, {"query": "q_proj", "key": "k_proj", "value": "v_proj", "output": "o_proj"}[projection]).weight
        if component == "feedForward":
            return getattr(layer.mlp, {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[projection]).weight
        raise ValueError("Unexpected NNJava parameter: " + name)

    parameters = {name: parameter(name) for name in weights}
    if len({id(p) for p in parameters.values()}) != len(list(model.parameters())):
        raise ValueError("Independent model/weight coverage differs")
    with torch.no_grad():
        for name, value in weights.items():
            if tuple(parameters[name].shape) != value.shape:
                raise ValueError("Weight shape differs: " + name)
            parameters[name].copy_(torch.from_numpy(value.copy()))
    model.eval()  # Exported VJP disables dropout; Java separately qualifies stochastic training/resume.
    cohorts = {}
    for cohort, math_reference in prepared["math"].items():
        model.zero_grad(set_to_none=True)
        base = directory / "math" / cohort
        count, maximum_logit, logit_count, loss_sum = 0, 0.0, 0, 0.0
        for batch in math_reference["batches"]:
            filename = batch["inputs"]
            if Path(filename).name != filename or digest(base / filename) != batch["inputs_sha256"]:
                raise ValueError("Reference inputs changed")
            inputs = json.loads((base / filename).read_text())
            rows, width = inputs["rows"], inputs["width"]
            tokens = torch.tensor(inputs["tokens"], dtype=torch.long).reshape(rows, width)
            labels = torch.tensor(inputs["labels"], dtype=torch.long)
            positions = torch.tensor(inputs["positions"], dtype=torch.long).reshape(rows, width)
            allowed = torch.tensor(inputs["allowed"], dtype=torch.bool).reshape(rows, 1, width, width)
            mask = torch.where(allowed, 0.0, -torch.inf)
            logits = model(tokens, attention_mask=mask, position_ids=positions, use_cache=False).logits
            if "selected_indices" in inputs:
                dense = torch.tensor(inputs["dense_labels"], dtype=torch.long).reshape(-1)
                indices = torch.nonzero(dense != -100, as_tuple=False).reshape(-1)
                if inputs["selected_indices"] != indices.tolist() or not torch.equal(labels, dense.index_select(0, indices)):
                    raise ValueError("Selected control labels/indexes changed original target mask")
                logits = logits.reshape(-1, logits.shape[-1]).index_select(0, indices)
            expected = tensors(base, batch["logits"])["logits"]
            actual = logits.detach().numpy()
            error = np.abs(actual.astype(np.float64) - expected)
            if actual.shape != expected.shape or not np.isfinite(actual).all() or np.any(error > .003 + .0003 * np.abs(expected)):
                raise ValueError("Independent logit gate failed: " + cohort)
            maximum_logit = max(maximum_logit, float(error.max())); logit_count += error.size
            # Labels are already shifted by the dataset; HF's internal causal-label shift must not run.
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
            targets = int((labels != -100).sum())
            if targets != inputs["supervised_targets"]:
                raise ValueError("Supervised target mask changed")
            loss_sum += float(loss.detach()) * targets; count += targets
            (loss * targets).backward()
        if count != math_reference["supervised_targets"] or count <= 0:
            raise ValueError("Incomplete supervised corpus")
        mean_loss = loss_sum / count
        if not math.isfinite(mean_loss) or abs(mean_loss - math_reference["loss"]) > .003 + .0003 * abs(math_reference["loss"]):
            raise ValueError("Independent cross-entropy gate failed")
        gradients = tensors(base, math_reference["gradients"])
        if gradients.keys() != parameters.keys():
            raise ValueError("Gradient parameter coverage differs")
        maximum, relative_max, cosine_min, gradient_count = 0.0, 0.0, 1.0, 0
        for name, value in gradients.items():
            expected = value.astype(np.float64)
            actual = (parameters[name].grad * np.float32(1.0 / count)).detach().numpy().astype(np.float64)
            difference = actual - expected
            maximum = max(maximum, float(np.max(np.abs(difference)))); gradient_count += expected.size
            if not np.isfinite(actual).all() or np.any(np.abs(difference) > 3e-4 * np.maximum(1, np.abs(expected))):
                raise ValueError("Independent gradient absolute gate failed: " + name)
            norm, actual_norm = np.linalg.norm(expected), np.linalg.norm(actual)
            if norm > 1e-10:
                relative = np.linalg.norm(difference) / norm
                cosine = np.sum(expected * actual) / (norm * actual_norm) if actual_norm else float("nan")
                relative_max = max(relative_max, float(relative)); cosine_min = min(cosine_min, float(cosine))
                if not np.isfinite(cosine) or relative > .01 or cosine < .9999:
                    raise ValueError(f"Independent gradient direction/L2 gate failed: {name}: {relative}, {cosine}")
        cohorts[cohort] = {"passed": True, "supervised_targets": count, "cross_entropy": mean_loss,
                           "logits_compared": int(logit_count), "maximum_logit_absolute_error": maximum_logit,
                           "gradient_values_compared": gradient_count, "maximum_gradient_absolute_error": maximum,
                           "maximum_gradient_relative_l2": relative_max, "minimum_gradient_cosine": cosine_min}
    result = {"schema": 1, "passed": True, "verification_only": True, "versions": versions,
              "prepared_sha256": digest(args.prepared), "cohorts": cohorts, "dtype": "float32", "device": "cpu", "attention": "eager",
              "gates": {"logits": ".003 + .0003 * abs(reference)", "gradient_absolute": "3e-4 * max(1,abs(reference))",
                        "gradient_relative_l2": .01, "gradient_cosine": .9999},
              "scope": "Full-parameter evaluation-mode VJP on the declared small decoder; Java separately checks dropout, optimizer and resume. No PyTorch operational dependency."}
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "cohorts": len(cohorts)}))


if __name__ == "__main__":
    main()
