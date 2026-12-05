import copy
import unittest
from benchmark_training import summarize, validate_report


class TrainingReportTest(unittest.TestCase):
    def report(self):
        return {"schema": 1, "provider": "vectrix", "phase": "timing", "simd": False,
                "configuration": {"width": 8, "vocabulary": 16, "sequence": 4, "batch": 1, "accumulation": 2, "blocks": 1},
                "warmups": 1, "iterations": 3, "reference_steps": 3, "vectrix": "5.0.0-alpha.1", "dynamisgpu": None,
                "correctness": {"passed": True, "compared_values": 100, "max_absolute_error": 0},
                "initial_parameters_sha256": "a"*64, "corpus_identity": "sha256:"+"b"*64, "precision": "FP32",
                "diagnostics": None,
                "samples": [{"iteration": i, "optimizer_step": 5+i, "valid_tokens": 7, "step_ns": 1000+i,
                             "valid_tokens_per_second": 7e9/(1000+i), "loss": 1.0} for i in range(3)]}

    def test_rejected_or_wrong_identity_workers_cannot_be_accepted(self):
        baseline = self.report()
        for section, key, value in [("correctness", "passed", False), ("correctness", "max_absolute_error", .01),
                                    ("correctness", "compared_values", 0), (None, "provider", "other"), (None, "simd", True)]:
            report = copy.deepcopy(baseline)
            (report[section] if section else report)[key] = value
            with self.assertRaises(ValueError):
                validate_report(report, "vectrix", "timing", False, baseline["configuration"], 1, 3)

    def test_samples_require_valid_token_counts_real_steps_and_no_diagnostics(self):
        baseline = self.report()
        validate_report(baseline, "vectrix", "timing", False, baseline["configuration"], 1, 3)
        for key, value in [("valid_tokens", 8), ("optimizer_step", 2), ("step_ns", 0), ("valid_tokens_per_second", float("nan"))]:
            report = copy.deepcopy(baseline); report["samples"][0][key] = value
            with self.assertRaises(ValueError):
                validate_report(report, "vectrix", "timing", False, baseline["configuration"], 1, 3)
        report = copy.deepcopy(baseline); report["diagnostics"] = {"logical": {}}
        with self.assertRaises(ValueError):
            validate_report(report, "vectrix", "timing", False, baseline["configuration"], 1, 3)

    def test_cohort_mismatch_is_not_summarized_as_a_comparison(self):
        first, second = self.report(), self.report()
        second["corpus_identity"] = "sha256:"+"c"*64
        with self.assertRaises(ValueError):
            summarize({"cpu-scalar": [first], "cpu-simd": [second]})
        result = summarize({"cpu-scalar": [first]})[0]
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["step_ms"]["median"], .001001)

    def test_execution_policy_cannot_be_ignored_or_mixed_between_forks(self):
        ordinary, checkpointed = self.report(), self.report()
        checkpointed["configuration"]["checkpoint_blocks"] = 2
        validate_report(checkpointed, "vectrix", "timing", False, checkpointed["configuration"], 1, 3)
        with self.assertRaises(ValueError):
            validate_report(checkpointed, "vectrix", "timing", False, ordinary["configuration"], 1, 3)
        with self.assertRaises(ValueError):
            summarize({"cpu-scalar": [ordinary, checkpointed]})
