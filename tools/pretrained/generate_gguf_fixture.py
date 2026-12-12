#!/usr/bin/env python3
"""Export original tiny or pinned local SmolLM2 weights to test GGUF, with independent Torch logits.

Development verification only. This is deliberately not a production quantizer or tokenizer converter.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from reference_environment import validate_versions


def q4_0(values, np):
    blocks = values.reshape(-1, 32)
    maximum = blocks[np.arange(len(blocks)), np.abs(blocks).argmax(axis=1)]
    scale = (-maximum / 8).astype('<f2')
    # Quantize against the stored half scale; ties round toward +infinity, with saturation.
    inverse = np.divide(1, scale.astype(np.float32), out=np.zeros_like(maximum), where=scale != 0)
    codes = np.clip(np.floor(blocks * inverse[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = np.empty((len(blocks), 18), dtype=np.uint8)
    packed[:, :2] = scale.view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = codes[:, :16] | (codes[:, 16:] << 4)
    decoded = ((codes.astype(np.float32) - 8) * scale.astype(np.float32)[:, None]).reshape(values.shape)
    return packed.tobytes(), decoded, codes.astype(np.float32) - 8, scale.astype(np.float32)


# DynamisMLKernels 0.2.0 contract v2 C2.1: 16 accumulators for passes of at most 16 rows (0.1.x's v1: 32 lanes).
ACCUMULATORS = 16
CONTRACT = 'q4_0-fp16-input-fixed-block-sums-v2'


def project_q4(input, codes, scales, torch, max_terms=4_194_304):
    """Independent Torch implementation of DynamisMLKernels' contract v2 C2.1 Q4_0 accumulation.

    Half activations times four-bit integer codes are exact FP32 products. Preserve
    the sequential within-block sums and scale once per block (fl(d s)). Up to 16 rows
    (SKINNY): block u goes to accumulator u % 16, each accumulator adds its blocks in
    order, then a fixed tree at strides 8, 4, 2, 1. Above 16 rows (TILED): blocks in
    order. Contract v1 (0.1.x) dealt blocks to 32 lanes; see CONTRACT. Ordinary GEMM
    over decoded weights differs.
    """
    dimensions = input.shape
    a = input.half().float().reshape(-1, codes.shape[1], 32)
    m, n, blocks = len(a), codes.shape[0], codes.shape[1]
    # Bound reference scratch for the large vocabulary projection. Each output
    # column retains exactly the same product/reduction order as the unchunked form.
    columns = max(1, max_terms // (m * blocks))
    if n > columns:
        return torch.cat([project_q4(input, codes[start:start + columns], scales[start:start + columns], torch, max_terms)
                          for start in range(0, n, columns)], dim=-1)
    sums = torch.zeros((m, n, blocks), dtype=torch.float32)
    for column in range(32):
        sums += a[:, None, :, column] * codes[None, :, :, column]
    terms = sums * scales[None, :, :]
    if m <= 16:
        lanes = torch.zeros((m, n, ACCUMULATORS), dtype=torch.float32)
        for block in range(blocks):
            lanes[:, :, block % ACCUMULATORS] += terms[:, :, block]
        for width in (8, 4, 2, 1):
            lanes[:, :, :width] += lanes[:, :, width:2 * width]
        output = lanes[:, :, 0]
    else:
        output = torch.zeros((m, n), dtype=torch.float32)
        for block in range(blocks):
            output += terms[:, :, block]
    return output.reshape(*dimensions[:-1], n)


def string(value):
    data = value.encode('utf-8')
    return struct.pack('<Q', len(data)) + data


def gguf(path, metadata, tensors):
    header = bytearray(struct.pack('<IIQQ', 0x46554747, 3, len(tensors), len(metadata)))
    for name, value in metadata.items():
        header += string(name)
        if isinstance(value, bool):
            header += struct.pack('<I?', 7, value)
        elif isinstance(value, str):
            header += struct.pack('<I', 8) + string(value)
        elif isinstance(value, float):
            header += struct.pack('<If', 6, value)
        else:
            header += struct.pack('<II', 4, value)
    offset = 0
    for name, dimensions, kind, payload in tensors:
        header += string(name) + struct.pack('<I', len(dimensions))
        header += struct.pack('<' + 'Q' * len(dimensions), *reversed(dimensions))
        header += struct.pack('<IQ', kind, offset)
        offset = (offset + len(payload) + 31) & ~31
    with path.open('wb') as output:
        output.write(header)
        output.write(bytes((-len(header)) % 32))
        for _, _, _, payload in tensors:
            output.write(payload)
            output.write(bytes((-len(payload)) % 32))


def export(model, directory, profile, versions, np, torch, tokenizer=None, source_manifest=None, benchmark_lengths=None, new_tokens=8):
    directory.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    metadata = {'general.architecture': 'llama', 'general.name': 'NNJava verification fixture',
                'llama.embedding_length': cfg.hidden_size, 'llama.block_count': cfg.num_hidden_layers,
                'llama.context_length': cfg.max_position_embeddings, 'llama.feed_forward_length': cfg.intermediate_size,
                'llama.attention.head_count': cfg.num_attention_heads, 'llama.attention.head_count_kv': cfg.num_key_value_heads,
                'llama.attention.layer_norm_rms_epsilon': float(cfg.rms_norm_eps),
                'llama.rope.freq_base': float(cfg.rope_parameters['rope_theta']),
                'llama.rope.dimension_count': cfg.hidden_size // cfg.num_attention_heads,
                'llama.rope.scaling.type': 'none', 'llama.rope.scaling.factor': 1.0,
                'llama.attention.sliding_window': 0, 'llama.attention.causal': True}
    mappings = {'model.embed_tokens.weight': 'token_embd.weight', 'model.norm.weight': 'output_norm.weight'}
    if not cfg.tie_word_embeddings:
        mappings['lm_head.weight'] = 'output.weight'
    for i in range(cfg.num_hidden_layers):
        source, target = f'model.layers.{i}.', f'blk.{i}.'
        mappings[source + 'input_layernorm.weight'] = target + 'attn_norm.weight'
        mappings[source + 'post_attention_layernorm.weight'] = target + 'ffn_norm.weight'
        for hf, ggml in [('q_proj', 'q'), ('k_proj', 'k'), ('v_proj', 'v'), ('o_proj', 'output')]:
            mappings[source + 'self_attn.' + hf + '.weight'] = target + 'attn_' + ggml + '.weight'
        for name in ('gate', 'up', 'down'):
            mappings[source + f'mlp.{name}_proj.weight'] = target + f'ffn_{name}.weight'
    tensors = []
    quantized = {}
    state = model.state_dict()
    for source, target in mappings.items():
        values = state[source].detach().cpu().float().numpy().copy()
        if values.ndim == 1 or profile == 'float':
            kind, payload, decoded = 0, values.astype('<f4').tobytes(), values
        elif profile == 'mixed' and (target == 'token_embd.weight' or target.endswith('attn_q.weight')):
            kind, payload = 1, values.astype('<f2').tobytes()
            decoded = values.astype('<f2').astype(np.float32)
        else:
            kind = 2
            payload, decoded, codes, scales = q4_0(values, np)
            quantized[source] = (torch.from_numpy(codes.reshape(values.shape[0], -1, 32)),
                                 torch.from_numpy(scales.reshape(values.shape[0], -1)))
        # GGUF Q/K use adjacent rotary pairs, whereas HF and NNJava use split halves.
        if target.endswith(('attn_q.weight', 'attn_k.weight')):
            heads = cfg.num_attention_heads if target.endswith('attn_q.weight') else cfg.num_key_value_heads
            dim = cfg.hidden_size // cfg.num_attention_heads
            row_bytes = len(payload) // values.shape[0]
            rows = np.frombuffer(payload, np.uint8).reshape(heads, 2, dim // 2, row_bytes)
            payload = rows.swapaxes(1, 2).copy().tobytes()
        tensors.append((target, values.shape, kind, payload))
        state[source].copy_(torch.from_numpy(decoded))
        print(f'Exported {target}: type={kind}, {len(payload)} bytes', flush=True)
    if cfg.tie_word_embeddings:
        model.tie_weights()
    path = directory / 'model.gguf'
    gguf(path, metadata, tensors)
    # Independent Torch reference for quantized projections, including their published summation order.
    originals = []
    if cfg.tie_word_embeddings and 'model.embed_tokens.weight' in quantized:
        quantized['lm_head.weight'] = quantized['model.embed_tokens.weight']
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name + '.weight' in quantized:
            codes, scales = quantized[name + '.weight']
            originals.append((module, module.forward))
            module.forward = lambda input, c=codes, s=scales: project_q4(input, c, s, torch)
    ids = [2, 5, 3, 7, 4, 11] if tokenizer is None else tokenizer.encode('The capital of France is Paris.', add_special_tokens=False).ids
    prompt = ids[:3] if tokenizer is None else tokenizer.encode('The capital of France is', add_special_tokens=False).ids
    with torch.inference_mode():
        logits = model(torch.tensor([ids]), use_cache=False).logits[0].tolist()
        result = model(torch.tensor([prompt]), use_cache=True)
        generated, rows = [], []
        for step in range(5):
            row = result.logits[0, -1].float()
            rows.append(row.tolist())
            token = int(row.argmax())
            generated.append(token)
            if step < 4:
                result = model(torch.tensor([[token]]), past_key_values=result.past_key_values, use_cache=True)
    if benchmark_lengths is not None:
        from generate_benchmark_reference import write_reference
        write_reference(model, tokenizer, source_manifest, versions, directory, benchmark_lengths, new_tokens, torch,
                        weights={'format': 'gguf-q4_0', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                 'contract': CONTRACT})
    for module, forward in originals:
        module.forward = forward
    reference = {'schema': 1, 'versions': versions, 'profile': profile, 'tied': cfg.tie_word_embeddings,
                 'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'gguf_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                 'reference': 'Independent Torch fixed block sums and skinny C2.1 v2 order (16 accumulators, tree 8/4/2/1)/tiled order; FP16 inputs; decoded GGUF embeddings; FP32 norms/attention',
                 'input_ids': ids, 'logits': logits, 'prompt': prompt, 'generated_ids': generated, 'generation_logits': rows}
    if source_manifest is not None:
        reference['source'] = source_manifest
    (directory / 'reference.json').write_text(json.dumps(reference, indent=2 if tokenizer is None else None) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Pinned, already downloaded SmolLM2-135M directory; offline only')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--benchmark-reference', action='store_true', help='Also write independent quantized benchmark trajectories; requires --model and fresh --output')
    parser.add_argument('--prompt-lengths', default='32,128,512')
    parser.add_argument('--new-tokens', type=int, default=8)
    args = parser.parse_args()
    lengths = [int(value) for value in args.prompt_lengths.split(',')]
    if args.benchmark_reference:
        if not args.model or not args.output or not lengths or len(set(lengths)) != len(lengths) or min(lengths) < 1 or args.new_tokens < 2:
            parser.error('Benchmark export needs --model, --output, unique positive prompt lengths and at least two new tokens')
        if args.output.exists() and any(args.output.iterdir()):
            parser.error('Choose an empty output directory; existing assets are never overwritten')
    versions = validate_versions()
    os.environ.setdefault('HF_HOME', str(Path(tempfile.gettempdir()) / 'nnjava-reference-cache'))
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.model:
        if not args.output:
            parser.error('--model requires --output')
        from fetch_smollm2 import verify
        source = verify(args.model)
        from tokenizers import Tokenizer
        model = LlamaForCausalLM.from_pretrained(str(args.model), local_files_only=True, dtype=torch.float32,
                                               attn_implementation='eager').cpu().eval()
        if args.benchmark_reference and max(lengths) + args.new_tokens - 1 > model.config.max_position_embeddings:
            parser.error('Benchmark trajectory exceeds model context capacity')
        export(model, args.output, 'q4', versions, np, torch, Tokenizer.from_file(str(args.model / 'tokenizer.json')), source,
               lengths if args.benchmark_reference else None, args.new_tokens)
    else:
        root = args.output or Path(__file__).resolve().parents[2] / 'nnjava-integration-tests/src/test/resources/pretrained/gguf'
        for profile, tied in [('q4', True), ('mixed', False), ('float', False)]:
            torch.manual_seed(417)
            config = LlamaConfig(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                 tie_word_embeddings=tied, rms_norm_eps=1e-5, rope_theta=100000)
            model = LlamaForCausalLM(config).float().eval()
            model.set_attn_implementation('eager')
            export(model, root / profile, profile, versions, np, torch)


if __name__ == '__main__':
    main()
