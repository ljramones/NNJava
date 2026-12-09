"""Distance of each logit source from the FP64 reference over the 40 teacher-forced rows.

Usage: python compare.py FIXTURE_DIR FP64.f64 [NAME=FILE.f32 ...]   (GPU dumps: 40 x vocab little-endian floats)
"""
import json, sys
from pathlib import Path
import numpy as np

fixture, exact = Path(sys.argv[1]), np.fromfile(sys.argv[2], '<f8')
doc = json.loads((fixture / 'benchmark-reference.json').read_text())
vocab, rows = doc['reference']['vocabulary_size'], doc['cases'][0]['rows']
exact = exact.reshape(-1, vocab)
fp32 = np.fromfile(fixture / doc['reference']['logits_file'], '<f4').reshape(-1, vocab)[rows].astype(np.float64)
sources = {'FP32 CPU reference (Torch)': fp32}
for arg in sys.argv[3:]:
    name, path = arg.split('=', 1)
    sources[name] = np.fromfile(path, '<f4').reshape(-1, vocab).astype(np.float64)
print(f"| Source | vs FP64: max abs | RMS | mean abs | strict-gate violations (0.03 + 0.003·|ref|) | vs FP32 CPU: max abs | RMS |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name, x in sources.items():
    e = np.abs(x - exact); f = np.abs(x - fp32)
    bad = int((e > 0.03 + 0.003 * np.abs(exact)).sum())
    print(f"| {name} | {e.max():.6f} | {np.sqrt((e**2).mean()):.7f} | {e.mean():.7f} | {bad} | {f.max():.6f} | {np.sqrt((f**2).mean()):.7f} |")
