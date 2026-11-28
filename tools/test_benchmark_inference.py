"""Portable checks for statistical aggregation; no models or native dependencies."""
import unittest
from benchmark_inference import distribution, summarize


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


if __name__ == "__main__":
    unittest.main()
