from benchmark_support import DYNAMISGPU_VERSION
import copy
import unittest

from profile_training_costs import STAGES, validate_report


class TrainingCostReportTest(unittest.TestCase):
    def report(self):
        return {"schema": 1, "accepted": True, "provider": "vectrix-gpu-exact", "phase": "readout", "checkpoint_blocks": 0,
                "prepared_sha256": "a" * 64, "simd": False, "cpu_backend_present": False, "vectrix": "5.0.0", "dynamisgpu": DYNAMISGPU_VERSION,
                "device": "METAL:test", "diagnostics_only": True,
                "correctness": {"passed": True, "compared_values": 1000, "max_absolute_error": 0, "max_gradient_relative_l2": 0, "minimum_gradient_cosine": 1},
                "samples": [{"step": 4, "supervised_tokens": 4, "loss": 1., "synchronized_wall_ns": 1000,
                             "attribution": {"serialized": True, "counts": {k: 2 for k in ("readout_forward", "readout_input_backward", "cross_entropy_forward", "cross_entropy_backward")},
                                             "operation_ns": {k: 100 for k in ("readout_forward", "readout_input_backward", "cross_entropy_forward", "cross_entropy_backward")}}}]}

    def validate(self, report):
        validate_report(report, "metal-exact", report["phase"], 0, "a" * 64, "b" * 64)

    def test_valid_attribution_is_accepted(self):
        self.validate(self.report())

    def test_cpu_fallback_identity_or_inexact_report_fails(self):
        for key, value in (("cpu_backend_present", True), ("prepared_sha256", "c" * 64), ("dynamisgpu", "other"), ("device", "cpu")):
            report = self.report(); report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): self.validate(report)
        for key, value in (("compared_values", 0), ("max_absolute_error", float("nan")), ("max_gradient_relative_l2", .004), ("minimum_gradient_cosine", .99)):
            report = self.report(); report["correctness"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): self.validate(report)

    def test_unobserved_readout_or_nonserialized_attribution_fails(self):
        report = self.report(); report["samples"][0]["attribution"]["counts"]["readout_input_backward"] = 0
        with self.assertRaises(ValueError): self.validate(report)
        report = self.report(); report["samples"][0]["attribution"]["serialized"] = False
        with self.assertRaises(ValueError): self.validate(report)
        report = self.report(); report["samples"][0]["attribution"]["operation_ns"]["readout_forward"] = 1001
        with self.assertRaises(ValueError): self.validate(report)

    def io_report(self):
        report = self.report(); report.update(phase="io", seed_sha256="b" * 64, byte_identical_roundtrips=True, checkpoint_bytes=541025469)
        report["samples"] = [{"iteration": i, "stages": {stage: {"elapsed_ns": 1000, "gc_millis": 0, "transfers": {"serialized": False}} for stage in STAGES}} for i in range(3)]
        return report

    def test_independent_io_stages_and_roundtrips_are_accepted(self):
        self.validate(self.io_report())

    def test_io_requires_original_hash_all_stages_and_passive_probe(self):
        for key, value in (("seed_sha256", "c" * 64), ("byte_identical_roundtrips", False)):
            report = self.io_report(); report[key] = value
            with self.assertRaises(ValueError): self.validate(report)
        for stage in STAGES:
            report = self.io_report(); del report["samples"][1]["stages"][stage]
            with self.assertRaises(ValueError): self.validate(report)
        report = self.io_report(); report["samples"][0]["stages"]["archive_read"]["transfers"]["serialized"] = True
        with self.assertRaises(ValueError): self.validate(report)
        report = self.io_report(); report["samples"][0]["stages"]["archive_read"]["elapsed_ns"] = 0
        with self.assertRaises(ValueError): self.validate(report)

    def test_seed_requires_golden_checkpoint_and_numerical_comparison(self):
        report = self.report(); report.update(phase="io-prepare", seed_sha256="b" * 64, seed_bytes=541025469)
        self.validate(report)
        changed = copy.deepcopy(report); changed["seed_sha256"] = "c" * 64
        with self.assertRaises(ValueError): self.validate(changed)

    def test_nonfinite_fractional_or_negative_timing_counters_cannot_pass(self):
        for value in (float("nan"), float("inf"), 1.5, -1):
            report = self.report(); report["samples"][0]["synchronized_wall_ns"] = value
            with self.assertRaises(ValueError): self.validate(report)
            report = self.report(); report["samples"][0]["attribution"]["operation_ns"]["other_execute"] = value
            with self.assertRaises(ValueError): self.validate(report)
            report = self.io_report(); report["samples"][0]["stages"]["archive_read"]["elapsed_ns"] = value
            with self.assertRaises(ValueError): self.validate(report)


if __name__ == "__main__":
    unittest.main()
