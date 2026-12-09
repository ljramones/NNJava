"""How much does end-to-end distance from FP64 move when only the attention value product (p·V) changes summation order?

Runs fp64_reference.forward in float32 with p·V summed in several valid FP32 orders (and one FP64-accumulated, the most
accurate per operation), and reports each run's distance from the FP64 reference. If the spread across equally valid
orders is as wide as the gap between the GPU's two orders, that gap is not evidence that one order is less accurate.
Each run is also scored against the gate's own FP32-attention oracle, whose worst case sets the documented bounds.
Usage: python order_ensemble.py FIXTURE_DIR FP64.f64 [fixed|paged]
"""
import json, math, sys
from pathlib import Path
import numpy as np
import torch
import fp64_reference as ref

fixture = Path(sys.argv[1]); exact = np.fromfile(sys.argv[2], '<f8'); mode = sys.argv[3] if len(sys.argv) > 3 else 'fixed'
doc = json.loads((fixture / 'benchmark-reference.json').read_text())
case, vocab = doc['cases'][0], doc['reference']['vocabulary_size']
exact = exact.reshape(-1, vocab)
oracle = np.fromfile(fixture / doc['reference']['logits_file'], '<f4').reshape(-1, vocab)[case['rows']].astype(np.float64)
meta, weights = ref.read_gguf(fixture / 'model.gguf')
ids = case['ids'] + case['generated_ids'][:-1]

def sequential(a, v, reverse=False):      # a [h, S, K], v [h, K, d]: one running FP32 sum over keys
    out = torch.zeros(a.shape[0], a.shape[1], v.shape[2], dtype=torch.float32)
    keys = range(a.shape[2] - 1, -1, -1) if reverse else range(a.shape[2])
    for j in keys: out += a[:, :, j:j + 1] * v[:, j:j + 1, :]
    return out

def blocked(a, v, block):                 # FP32 partial sums per key block, then a running sum of blocks
    out = torch.zeros(a.shape[0], a.shape[1], v.shape[2], dtype=torch.float32)
    for j in range(0, a.shape[2], block): out += torch.matmul(a[:, :, j:j + block], v[:, j:j + block, :])
    return out

def tree(a, v):                           # pairwise tree over keys
    terms = a.unsqueeze(-1) * v.unsqueeze(1)  # [h, S, K, d]
    while terms.shape[2] > 1:
        if terms.shape[2] % 2: terms = torch.cat([terms, torch.zeros_like(terms[:, :, :1])], 2)
        terms = terms[:, :, 0::2] + terms[:, :, 1::2]
    return terms[:, :, 0]

orders = {
    'BLAS matmul (Accelerate)': lambda a, v: torch.matmul(a, v),
    'sequential': lambda a, v: sequential(a, v),
    'sequential, reversed': lambda a, v: sequential(a, v, True),
    'blocks of 32': lambda a, v: blocked(a, v, 32),
    'blocks of 128': lambda a, v: blocked(a, v, 128),
    'pairwise tree': tree,
    'FP64 accumulation, rounded to FP32': lambda a, v: torch.matmul(a.double(), v.double()).float(),
}

real_matmul = torch.Tensor.__matmul__
for name, pv in orders.items():
    def patched(self, other, pv=pv):
        # Only the attention value product has this signature: probabilities [h, S, S] times values [h, S, d].
        if self.dim() == 3 and other.dim() == 3 and self.shape[2] == other.shape[1] == self.shape[1] and other.shape[2] < self.shape[2]:
            return pv(self, other)
        return real_matmul(self, other)
    torch.Tensor.__matmul__ = patched
    with torch.inference_mode():
        rows = ref.forward(meta, weights, ids, torch.float32, paged=mode == 'paged')[len(case['ids']) - 1:].double().numpy()
    torch.Tensor.__matmul__ = real_matmul
    e, o = np.abs(rows - exact), np.abs(rows - oracle)
    bad, obad = int((e > 0.03 + 0.003 * np.abs(exact)).sum()), int((o > 0.03 + 0.003 * np.abs(oracle)).sum())
    greedy = [int(r.argmax()) for r in rows] == case['generated_ids']
    print(f'| {mode} | {name} | {e.max():.6f} | {np.sqrt((e ** 2).mean()):.7f} | {bad} | {o.max():.6f} | {np.sqrt((o ** 2).mean()):.7f} | {obad} | {greedy} |', flush=True)
