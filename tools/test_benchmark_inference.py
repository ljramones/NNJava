"""Portable checks for statistical aggregation; no models or native dependencies."""
import unittest
from benchmark_inference import distribution, summarize, validate_reference_cohort
import copy


class BenchmarkStatisticsTest(unittest.TestCase):
    def test_median_nearest_rank_p95_and_sample_count(self):
        result = distribution(list(range(1, 21)))
        self.assertEqual(result["n"], 20)
        self.assertEqual(result["median"], 10.5)
        self.assertEqual(result["p95"], 19)
        self.assertGreater(result["sample_stddev"], 0)
        for invalid in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                distribution(invalid)

    def test_aggregation_keeps_forks_and_cache_lengths(self):
        def worker(rate):
            sample = {"prefill_tokens_per_second": rate, "decode_tokens_per_second": rate / 2,
                      "first_token_ns": 2000000, "request_ns": 5000000,
                      "inter_token_ns": [1000000, 2000000], "decode_call_ns": [900000, 1800000]}
            return {"provider": "vectrix", "policy": "fp32", "cases": [
                {"prompt_tokens": 32, "correctness": {"maximum_absolute_error": .0001}, "samples": [sample]}]}
        diagnostics = {"cpu-scalar": {"cases": [{"prompt_tokens": 32, "diagnostics": {"native": None}}]}}
        rows = summarize({"cpu-scalar": [worker(10), worker(20)]}, diagnostics)
        self.assertEqual(rows[0]["forks"], 2)
        self.assertEqual(rows[0]["samples"], 2)
        self.assertEqual(rows[0]["prefill_tokens_per_second"]["median"], 15)
        self.assertEqual([d["cache_tokens"] for d in rows[0]["decode_by_cache_length"]], [33, 34])
        self.assertEqual(rows[0]["decode_by_cache_length"][1]["inter_token_ms"]["median"], 2)

    def test_quantized_comparison_requires_common_prompts_but_separate_trajectories(self):
        floating = {"model": "pinned", "revision": "revision", "files": {"model.safetensors": "hash"}, "new_tokens": 2,
                    "cases": [{"prompt_tokens": 2, "ids": [3, 4], "generated_ids": [5, 6]}]}
        quantized = copy.deepcopy(floating)
        quantized["weights"] = {"format": "gguf-q4_0"}
        quantized["cases"][0]["generated_ids"] = [7, 8]
        validate_reference_cohort(floating, quantized)
        for key, value in [("new_tokens", 3), ("revision", "other"), ("files", {})]:
            bad = copy.deepcopy(quantized); bad[key] = value
            with self.assertRaises(ValueError): validate_reference_cohort(floating, bad)
        bad = copy.deepcopy(quantized); bad["cases"][0]["ids"] = [3, 9]
        with self.assertRaises(ValueError): validate_reference_cohort(floating, bad)
        with self.assertRaises(ValueError): validate_reference_cohort(floating, floating)

    def test_summary_retains_quantized_identity_and_storage(self):
        sample = {"prefill_tokens_per_second": 10, "decode_tokens_per_second": 20,
                  "first_token_ns": 2000000, "request_ns": 3000000, "inter_token_ns": [1000000], "decode_call_ns": [900000]}
        worker = {"provider": "dynamis-gpu-throughput", "policy": "fp32", "weight_format": "gguf-q4_0",
                  "weight_sha256": "packed-hash", "weight_storage_bytes": 576, "reference_metadata_sha256": "q4-reference",
                  "cases": [{"prompt_tokens": 32, "correctness": {"maximum_absolute_error": .01}, "samples": [sample]}]}
        rows = summarize({"metal-q4": [worker]}, {"metal-q4": {"cases": [{"prompt_tokens": 32, "diagnostics": {"native": None}}]}})
        self.assertEqual((rows[0]["weight_format"], rows[0]["weight_sha256"], rows[0]["weight_storage_bytes"], rows[0]["reference_sha256"]),
                         ("gguf-q4_0", "packed-hash", 576, "q4-reference"))


if __name__ == "__main__":
    unittest.main()
