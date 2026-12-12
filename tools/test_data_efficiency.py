from benchmark_support import DYNAMISGPU_VERSION
import copy
import math
import unittest

from benchmark_data_efficiency import validate_report, validate_sample


class DataEfficiencyReportTest(unittest.TestCase):
    def sample(self, epoch=1):
        return {"supervised_targets": 95, "materialized_input_slots": 640, "real_input_pairs": 335,
                "processed_input_slots": 640, "processed_real_pairs": 335, "microbatches": 5,
                "epoch": epoch, "loss": 3.0}

    def report(self):
        metrics = {"loss": 3., "perplexity": math.exp(3), "supervised_targets": 52}
        return {"schema": 1, "accepted": True, "provider": "vectrix-gpu-exact", "phase": "verify", "checkpoint_blocks": 2,
                "cohort": "unpacked-fixed", "prepared_sha256": "a" * 64, "simd": False,
                "cpu_backend_present": False, "vectrix": "5.0.0", "dynamisgpu": DYNAMISGPU_VERSION, "device": "METAL:test",
                "correctness": {"passed": True, "compared_values": 100, "max_absolute_error": 0,
                                "max_gradient_relative_l2": 0, "minimum_gradient_cosine": 1},
                "qualification": {"byte_identical_resume": True, "complete_corpus_each_update": True,
                                  "epoch_samples": [self.sample(i + 1) for i in range(8)],
                                  "final_checkpoint_sha256": "b" * 64, "validation_before": metrics, "validation_after": metrics}}

    def validate(self, report, phase="verify", reference=None):
        validate_report(report, "metal-exact", phase, 2, "unpacked-fixed", "a" * 64, 95, reference)

    def test_complete_training_and_cpu_reference_are_accepted(self):
        self.validate(self.report(), reference=self.report())

    def test_identity_cohort_native_provider_and_pins_are_required(self):
        for key, value in (("cohort", "packed-preserve"), ("prepared_sha256", "b" * 64), ("accepted", False),
                           ("checkpoint_blocks", 0), ("cpu_backend_present", True), ("device", "VULKAN:test"),
                           ("dynamisgpu", "1.15.0"), ("vectrix", "4.0.0"), ("simd", True)):
            report = self.report(); report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(report)

    def test_gradient_gates_reject_nonfinite_unchecked_or_inexact_results(self):
        for key, value in (("passed", False), ("compared_values", 0), ("max_absolute_error", .000001),
                           ("max_absolute_error", float("nan")), ("max_gradient_relative_l2", .004),
                           ("max_gradient_relative_l2", float("inf")), ("minimum_gradient_cosine", .99)):
            report = self.report(); report["correctness"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(report)

    def test_resume_and_equal_corpus_checks_cannot_be_omitted(self):
        for key in ("byte_identical_resume", "complete_corpus_each_update"):
            report = self.report(); report["qualification"][key] = False
            with self.assertRaises(ValueError): self.validate(report)
        report = self.report(); report["qualification"]["epoch_samples"].pop()
        with self.assertRaises(ValueError): self.validate(report)
        report = self.report(); report["qualification"]["epoch_samples"][1]["supervised_targets"] = 190
        with self.assertRaises(ValueError): self.validate(report)

    def test_work_counts_and_padding_are_bound_to_the_cpu_cohort(self):
        for key in ("microbatches", "materialized_input_slots", "real_input_pairs", "processed_input_slots", "processed_real_pairs"):
            report = self.report(); report["qualification"]["epoch_samples"][0][key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(report, reference=self.report())
        sample = self.sample(); sample["real_input_pairs"] = 641
        with self.assertRaises(ValueError): validate_sample(sample)

    def test_heldout_targets_and_nonfinite_metrics_are_rejected(self):
        for key, value in (("supervised_targets", 51), ("loss", float("nan")), ("perplexity", float("inf"))):
            report = copy.deepcopy(self.report()); report["qualification"]["validation_after"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(report, reference=self.report())

    def timing(self):
        report = self.report(); report["phase"] = "timing"; report["diagnostics"] = None
        report["samples"] = [dict(self.sample(i), step_ns=1000, supervised_targets_per_second=95e6) for i in range(4, 9)]
        return report

    def test_timing_requires_five_complete_update_samples_and_no_proxy(self):
        self.validate(self.timing(), "timing", self.report())
        report = self.timing(); report["diagnostics"] = {"counts": {}}
        with self.assertRaises(ValueError): self.validate(report, "timing", self.report())
        report = self.timing(); report["samples"].pop()
        with self.assertRaises(ValueError): self.validate(report, "timing", self.report())
        report = self.timing(); report["samples"][0]["supervised_targets_per_second"] *= 8
        with self.assertRaises(ValueError): self.validate(report, "timing", self.report())

    def test_diagnostics_require_an_untimed_observed_peak(self):
        report = self.report(); report.update(phase="diagnostics", samples=[], diagnostics={"baseline_tensor_bytes": 100, "observed_peak_tensor_bytes": 200})
        self.validate(report, "diagnostics", self.report())
        report["diagnostics"]["observed_peak_tensor_bytes"] = 99
        with self.assertRaises(ValueError): self.validate(report, "diagnostics", self.report())


if __name__ == "__main__":
    unittest.main()
