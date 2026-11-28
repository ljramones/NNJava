#!/usr/bin/env python3
"""Prepare pinned, offline FP32 reference trajectories for real-model benchmarking."""
import argparse
import json
import os
from pathlib import Path
import platform

from fetch_smollm2 import verify, sha256
from reference_environment import validate_versions

TEXT = ("Java is a programming language. Neural networks process sequences of tokens. "
        "A transformer uses attention to model relationships between tokens. "
        "This benchmark compares reproducible inference with fixed inputs and weights.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt-lengths", default="32,128,512")
    parser.add_argument("--new-tokens", type=int, default=8)
    args = parser.parse_args()
    lengths = [int(n) for n in args.prompt_lengths.split(",")]
    if not lengths or len(set(lengths)) != len(lengths) or min(lengths) < 1 or args.new_tokens < 2:
        parser.error("Unique positive prompt lengths and at least two generated tokens required")
    manifest = verify(args.directory)
    versions = validate_versions()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(args.output / ".reference-cache"))
    import torch
    from tokenizers import Tokenizer
    from transformers import LlamaForCausalLM
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model = LlamaForCausalLM.from_pretrained(str(args.directory), local_files_only=True,
                                            dtype=torch.float32, attn_implementation="eager").cpu().eval()
    if max(lengths) + args.new_tokens - 1 > model.config.max_position_embeddings:
        parser.error("Prompt and decode exceed checkpoint context capacity")
    tokenizer = Tokenizer.from_file(str(args.directory / "tokenizer.json"))
    write_reference(model, tokenizer, manifest, versions, args.output, lengths, args.new_tokens, torch)

def write_reference(model, tokenizer, manifest, versions, output_directory, lengths, new_tokens, torch, weights=None):
    """Write trajectories for the supplied independent model, including an explicitly quantized model."""
    output_directory.mkdir(parents=True, exist_ok=True)
    metadata_path = output_directory / "benchmark-reference.json"
    logits_path = output_directory / "benchmark-logits.f32"
    if metadata_path.exists() or logits_path.exists():
        raise ValueError("Output already exists; choose a fresh reference directory")
    unit = tokenizer.encode(TEXT, add_special_tokens=False).ids
    cases, row_number = [], 0
    with torch.inference_mode(), logits_path.open("xb") as output:
        for length in lengths:
            ids = (unit * ((length + len(unit) - 1) // len(unit)))[:length]
            result = model(torch.tensor([ids], dtype=torch.long), use_cache=True)
            generated, rows, margins = [], [], []
            for step in range(new_tokens):
                logits = result.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite reference logits")
                output.write(logits.numpy().astype("<f4", copy=False).tobytes())
                selected = int(logits.argmax())
                top = torch.topk(logits, 2).values
                margins.append(float(top[0] - top[1]))
                generated.append(selected)
                rows.append(row_number)
                row_number += 1
                if step + 1 < new_tokens:
                    result = model(torch.tensor([[selected]]), past_key_values=result.past_key_values, use_cache=True)
            cases.append({"prompt_tokens": length, "ids": ids, "generated_ids": generated,
                          "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
                          "rows": rows, "minimum_top_two_margin": min(margins)})
            print(f"Reference: prompt={length}, generated={len(generated)}, minimum margin={min(margins):.6g}", flush=True)
    document = {"schema": 1, "model": manifest["model"], "revision": manifest["revision"], "files": manifest["files"],
                "reference": {"versions": versions, "python": platform.python_version(), "device": "cpu", "dtype": "float32",
                              "attention": "eager", "threads": 1, "logits_file": logits_path.name,
                              "logits_sha256": sha256(logits_path), "rows": row_number, "vocabulary_size": model.config.vocab_size},
                "precision_gates": {"fp32": {"absolute": .003, "relative": .0003},
                                    "paged-fp16": {"absolute": .03, "relative": .003}},
                "prompt_policy": {"text": TEXT, "construction": "Repeat tokenized text and truncate to each exact token length"},
                "new_tokens": new_tokens, "cases": cases}
    if weights is not None:
        document["weights"] = weights
    document["generator_sha256"] = sha256(Path(__file__))
    metadata_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {row_number} all-vocabulary rows: {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
