"""FP64 reference for NNJava's Q4-FP16-LONG fixed-KV workload: SmolLM2-135M Q4_0, 512 prompt + 40 teacher-forced tokens.

It reads the exact Q4_0 GGUF the GPU runs (fixture fp32-attention/model.gguf) and uses the semantics of NNJava's FP32
reference (tools/pretrained/generate_gguf_fixture.py): decoded Q4_0 weights, projection inputs rounded to FP16, decoded
embeddings, tied head, split-half RoPE, eager causal attention. Every sum, norm, RoPE angle and softmax runs in the
chosen dtype (no hidden float32 casts, unlike HF's RMSNorm and eager softmax).

Usage: python fp64_reference.py FIXTURE_DIR OUT_PREFIX [float64|float32]
Writes OUT_PREFIX.f64 (40 x 49152 little-endian doubles: the logits at the reference's 40 rows) and OUT_PREFIX.json.
"""
import hashlib, json, math, struct, sys
from pathlib import Path
import numpy as np
import torch


def read_gguf(path):
    data = Path(path).read_bytes()
    magic, version, n_tensors, n_kv = struct.unpack_from('<IIQQ', data, 0)
    assert magic == 0x46554747 and version == 3, 'not a GGUF v3 file'
    off = 24

    def string(o):
        (n,) = struct.unpack_from('<Q', data, o)
        return data[o + 8:o + 8 + n].decode(), o + 8 + n

    meta = {}
    for _ in range(n_kv):
        key, off = string(off)
        (kind,) = struct.unpack_from('<I', data, off); off += 4
        if kind == 7: meta[key] = bool(data[off]); off += 1
        elif kind == 8: meta[key], off = string(off)
        elif kind == 6: (meta[key],) = struct.unpack_from('<f', data, off); off += 4
        elif kind == 4: (meta[key],) = struct.unpack_from('<I', data, off); off += 4
        else: raise ValueError(f'metadata type {kind}')
    infos = []
    for _ in range(n_tensors):
        name, off = string(off)
        (nd,) = struct.unpack_from('<I', data, off); off += 4
        dims = struct.unpack_from('<' + 'Q' * nd, data, off); off += 8 * nd
        kind, toff = struct.unpack_from('<IQ', data, off); off += 12
        infos.append((name, tuple(reversed(dims)), kind, toff))
    base = (off + 31) & ~31
    heads, kv_heads = meta['llama.attention.head_count'], meta['llama.attention.head_count_kv']
    head_dim = meta['llama.embedding_length'] // heads
    tensors = {}
    for name, shape, kind, toff in infos:
        count = math.prod(shape)
        if kind == 0:
            t = np.frombuffer(data, '<f4', count, base + toff).astype(np.float64).reshape(shape)
        elif kind == 2:
            blocks = count // 32
            raw = np.frombuffer(data, np.uint8, blocks * 18, base + toff).reshape(blocks, 18)
            scale = raw[:, :2].copy().view('<f2').astype(np.float64).reshape(blocks)
            codes = np.concatenate([raw[:, 2:] & 15, raw[:, 2:] >> 4], axis=1).astype(np.float64) - 8
            t = (codes * scale[:, None]).reshape(shape)
            # The exporter stores Q/K rows in GGUF's adjacent-pair RoPE order; undo it (split halves, as HF and NNJava).
            if name.endswith(('attn_q.weight', 'attn_k.weight')):
                h = heads if name.endswith('attn_q.weight') else kv_heads
                t = t.reshape(h, head_dim // 2, 2, shape[1]).swapaxes(1, 2).reshape(shape)
        else:
            raise ValueError(f'tensor type {kind} for {name}')
        tensors[name] = t
    return meta, tensors


def forward(meta, weights, ids, dt, capture=None, paged=False, prefill_rows=512):
    """paged=True emulates the throughput tier's paged FP16 cache: K and V stored in FP16, and in the prefill rows
    (positions below prefill_rows) the Metal matrix flash attention's FP16 unnormalized probabilities, normalized by
    the FP32 sum of the unrounded ones. Decode rows keep FP32 probabilities. An emulation, not the kernels' exact order."""
    D = meta['llama.embedding_length']; H = meta['llama.attention.head_count']; KVH = meta['llama.attention.head_count_kv']
    HD = D // H; L = meta['llama.block_count']; eps = float(meta['llama.attention.layer_norm_rms_epsilon'])
    theta = float(meta['llama.rope.freq_base'])
    W = {k: torch.from_numpy(v).to(dt) for k, v in weights.items()}
    S = len(ids)
    x = W['token_embd.weight'][torch.tensor(ids)]
    inv = 1.0 / (torch.tensor(theta, dtype=dt) ** (torch.arange(0, HD, 2, dtype=dt) / HD))
    ang = torch.arange(S, dtype=dt)[:, None] * inv[None, :]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)

    def rope(t):
        return t * cos + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * sin

    def norm(t, w):
        return t * torch.rsqrt((t * t).mean(-1, keepdim=True) + eps) * w

    def proj(t, w):  # the Q4_0 contract: FP16 activations times decoded weights
        return t.half().to(dt) @ w.T

    mask = torch.full((S, S), float('-inf'), dtype=dt).triu(1)
    for i in range(L):
        p = f'blk.{i}.'
        h = norm(x, W[p + 'attn_norm.weight'])
        q = rope(proj(h, W[p + 'attn_q.weight']).view(S, H, HD).transpose(0, 1))
        k = rope(proj(h, W[p + 'attn_k.weight']).view(S, KVH, HD).transpose(0, 1)).repeat_interleave(H // KVH, 0)
        v = proj(h, W[p + 'attn_v.weight']).view(S, KVH, HD).transpose(0, 1).repeat_interleave(H // KVH, 0)
        if paged: k, v = k.half().to(dt), v.half().to(dt)
        scores = q @ k.transpose(1, 2) / math.sqrt(HD) + mask
        a = torch.softmax(scores, -1)
        if capture is not None: capture(i, a, v)
        out = a @ v
        if paged:
            e = torch.exp(scores - scores.max(-1, keepdim=True).values)
            prefill = (e.half().to(dt) @ v) / e.sum(-1, keepdim=True)
            out = torch.cat([prefill[:, :prefill_rows], out[:, prefill_rows:]], 1)
        x = x + proj(out.transpose(0, 1).reshape(S, D), W[p + 'attn_output.weight'])
        h = norm(x, W[p + 'ffn_norm.weight'])
        x = x + proj(torch.nn.functional.silu(proj(h, W[p + 'ffn_gate.weight'])) * proj(h, W[p + 'ffn_up.weight']),
                     W[p + 'ffn_down.weight'])
    return proj(norm(x, W['output_norm.weight']), W['token_embd.weight'])


if __name__ == '__main__':
    fixture, out = Path(sys.argv[1]), Path(sys.argv[2])
    dt = {'float64': torch.float64, 'float32': torch.float32}[sys.argv[3] if len(sys.argv) > 3 else 'float64']
    torch.set_num_threads(8)
    gguf = fixture / 'model.gguf'
    doc = json.loads((fixture / 'benchmark-reference.json').read_text())
    case = doc['cases'][0]
    prompt, generated = case['ids'], case['generated_ids']
    meta, weights = read_gguf(gguf)
    with torch.inference_mode():
        logits = forward(meta, weights, prompt + generated[:-1], dt)
    rows = logits[len(prompt) - 1:].to(torch.float64).numpy()
    assert rows.shape == (len(generated), doc['reference']['vocabulary_size'])
    out.with_suffix('.f64').write_bytes(rows.astype('<f8').tobytes())
    out.with_suffix('.json').write_text(json.dumps(dict(
        dtype=str(dt), torch=torch.__version__, numpy=np.__version__,
        gguf_sha256=hashlib.sha256(gguf.read_bytes()).hexdigest(), rows=len(generated),
        greedy_matches_reference=[int(r.argmax()) for r in rows] == generated,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1) + '\n')
    print(f'{dt}: wrote {rows.shape}; greedy trajectory equals the reference: {[int(r.argmax()) for r in rows] == generated}')
