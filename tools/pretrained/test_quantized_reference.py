"""Run in the pinned reference environment; Python/Torch remain verification-only."""
import unittest
import torch
from generate_gguf_fixture import project_q4
from diagnose_quantized_precision import rounded_attention, compare_prefixes, label
import numpy as np


class QuantizedReferenceTest(unittest.TestCase):
    def test_precision_diagnostic_rounds_only_the_declared_boundaries(self):
        query = torch.tensor([1.0003, -.012345], dtype=torch.float32)
        key, value = query * 3, query * -5
        def capture(module, q, k, v, **kwargs): return q, k, v, kwargs
        q, k, v, options = rounded_attention(capture, "fp16-qkv")(None, query, key, value, scaling=.125)
        self.assertTrue(torch.equal(q, query.half().float()))
        self.assertTrue(torch.equal(k, key.half().float()))
        self.assertTrue(torch.equal(v, value.half().float()))
        self.assertEqual(options, {"scaling": .125})
        q, k, v, _ = rounded_attention(capture, "fp32-q-fp16-kv")(None, query, key, value)
        self.assertIs(q, query)
        self.assertTrue(torch.equal(k, key.half().float()))
        self.assertTrue(torch.equal(v, value.half().float()))
        with self.assertRaises(ValueError): rounded_attention(capture, "unknown")

    def test_drift_comparison_excludes_values_after_token_histories_diverge(self):
        case = {"ids": [0], "prompt_tokens": 1, "generated_ids": [1, 1], "rows": [0, 1]}
        baseline = {"model": "model", "revision": "rev", "files": {}, "weights": {"sha256": "weights"}, "new_tokens": 2, "cases": [case]}
        diagnostic = dict(baseline, cases=[dict(case, generated_ids=[2, 1])])
        original = np.array([[.25, 0, 0], [0, 0, 0]], dtype=np.float32)
        changed = np.array([[.29, 0, 0], [100, 100, 100]], dtype=np.float32)
        result = compare_prefixes(baseline, diagnostic, original, changed, np)[0]
        self.assertFalse(result["greedy_ids_match"])
        self.assertEqual(result["compared_prefix_rows"], 1)
        self.assertEqual(result["compared_logits"], 3)
        self.assertEqual(result["violations"], 1)
        bad = dict(diagnostic, cases=[dict(case, ids=[2])])
        with self.assertRaises(ValueError): compare_prefixes(baseline, bad, original, changed, np)

    def test_only_the_fp16_qkv_reference_can_be_declared_for_the_exact_tier(self):
        original = {"schema": 1, "reference": {"device": "cpu", "logits_sha256": "x"}, "cases": []}
        diagnostic = label(original, "fp32-q-fp16-kv", "tool", "baseline")
        self.assertTrue(diagnostic["diagnostic_only"])
        self.assertNotIn("acceptance", diagnostic)
        self.assertEqual(diagnostic["reference"]["attention_inputs"], "fp32-q-fp16-kv")
        self.assertEqual(diagnostic["comparison_baseline_sha256"], "baseline")
        declared = label(original, "fp16-qkv", "tool", "baseline", exact_tier=True)
        self.assertNotIn("diagnostic_only", declared)
        self.assertEqual(declared["acceptance"]["tier"], "exact")
        self.assertEqual(declared["acceptance"]["gate"], "Q4-FP16-LONG")
        self.assertEqual((declared["reference"]["attention_inputs"], declared["reference"]["probabilities"]), ("fp16-qkv", "fp32"))
        self.assertNotIn("attention_inputs", original["reference"])
        with self.assertRaises(ValueError): label(original, "fp32-q-fp16-kv", "tool", "baseline", exact_tier=True)
        with self.assertRaises(ValueError): label(diagnostic, "fp16-qkv", "tool", "baseline", exact_tier=True)
        with self.assertRaises(ValueError): label(original, "unknown", "tool", "baseline")

    def test_column_chunking_preserves_skinny_and_tiled_accumulation_bits(self):
        torch.manual_seed(47)
        torch.set_num_threads(1)
        codes = torch.randint(-8, 8, (11, 35, 32)).float()
        scales = torch.randn(11, 35).half().float()
        for rows in (1, 16, 17, 32):
            values = torch.randn(1, rows, 35 * 32)
            full = project_q4(values, codes, scales, torch)
            chunked = project_q4(values, codes, scales, torch, max_terms=rows * 35 * 3)
            self.assertTrue(torch.equal(full.view(torch.int32), chunked.view(torch.int32)), rows)

    def test_skinny_follows_contract_v2_sixteen_accumulators(self):
        """Up to 16 rows, C2.1 v2: block u to accumulator u % 16, each in order, then strides 8, 4, 2, 1; TILED above."""
        torch.manual_seed(53)
        torch.set_num_threads(1)
        codes = torch.randint(-8, 8, (5, 35, 32)).float()
        scales = torch.randn(5, 35).half().float()
        for rows in (1, 16, 17):
            values = torch.randn(1, rows, 35 * 32).half().float()
            got = project_q4(values, codes, scales, torch).reshape(rows, 5)
            a = values.reshape(rows, 35, 32).numpy()
            c, d = codes.numpy(), scales.numpy()
            for i in range(rows):
                for j in range(5):
                    terms = []
                    for u in range(35):
                        s = np.float32(0)
                        for t in range(32):
                            s = np.float32(s + np.float32(a[i, u, t] * c[j, u, t]))   # exact products
                        terms.append(np.float32(d[j, u] * s))
                    if rows <= 16:
                        acc = [np.float32(0)] * 16
                        for u, term in enumerate(terms):
                            acc[u % 16] = np.float32(acc[u % 16] + term)
                        for width in (8, 4, 2, 1):
                            for t in range(width):
                                acc[t] = np.float32(acc[t] + acc[t + width])
                        want = acc[0]
                    else:
                        want = np.float32(0)
                        for term in terms:
                            want = np.float32(want + term)
                    self.assertEqual(np.float32(got[i, j].item()).view(np.int32), want.view(np.int32), (rows, i, j))


if __name__ == '__main__':
    unittest.main()
