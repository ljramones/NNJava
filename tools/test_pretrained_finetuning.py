import copy
import math
import unittest
from qualify_pretrained_finetuning import java_command, validate_report


class PretrainedFineTuningReportTest(unittest.TestCase):
    def report(self):
        metrics = {"loss": 2., "perplexity": math.exp(2), "supervised_tokens": 4}
        qualification = {key: True for key in ("frozen_base_unchanged", "frozen_gradients_absent", "byte_identical_resume", "adapter_reload", "merge_parity", "bit_exact_unmerge", "cross_provider_cpu_adapter_reload")}
        qualification.update(training_before=metrics, training_after={**metrics, "loss": 1.}, validation_before=metrics, validation_after=metrics)
        return {"schema": 1, "accepted": True, "provider": "dynamis-gpu-throughput", "phase": "verify", "checkpoint_blocks": 2,
                "simd": False, "prepared_sha256": "a" * 64, "cpu_backend_present": False, "vectrix": "4.1.0", "dynamisgpu": "1.14.1",
                "correctness": {"passed": True, "compared_values": 100, "max_absolute_error": .00001, "max_gradient_relative_l2": .00001, "minimum_gradient_cosine": .999999},
                "qualification": qualification}

    def validate(self, report):
        validate_report(report, "metal-throughput", "verify", 2, "a" * 64)

    def test_completed_report_is_accepted(self):
        self.validate(self.report())

    def test_cpu_fallback_wrong_policy_or_missing_reference_cannot_pass(self):
        for key, value in [("cpu_backend_present", True), ("checkpoint_blocks", 0), ("prepared_sha256", "b" * 64), ("accepted", False), ("dynamisgpu", "other")]:
            report = self.report(); report[key] = value
            with self.assertRaises(ValueError): self.validate(report)

    def test_nonfinite_or_unchecked_gradient_reports_are_rejected(self):
        for key, value in [("passed", False), ("compared_values", 0), ("max_absolute_error", float("nan")),
                           ("max_gradient_relative_l2", float("nan")), ("max_gradient_relative_l2", .004), ("minimum_gradient_cosine", .99), ("minimum_gradient_cosine", float("nan"))]:
            report = self.report(); report["correctness"][key] = value
            with self.assertRaises(ValueError): self.validate(report)

    def test_each_persistence_and_frozen_base_check_is_mandatory(self):
        baseline = self.report()
        for key, value in baseline["qualification"].items():
            if value is True:
                report = copy.deepcopy(baseline); report["qualification"][key] = False
                with self.assertRaises(ValueError): self.validate(report)

    def test_missing_learning_or_nonfinite_heldout_metrics_fail(self):
        report = self.report(); report["qualification"]["training_after"]["loss"] = 3
        with self.assertRaises(ValueError): self.validate(report)
        report = self.report(); report["qualification"]["validation_after"]["perplexity"] = float("inf")
        with self.assertRaises(ValueError): self.validate(report)

    def test_gpu_command_resolves_native_runtime_and_simd_is_explicit(self):
        gpu = java_command([], "metal-exact")
        self.assertIn("--enable-native-access=org.dynamisengine.gpu.metal", gpu)
        self.assertNotIn("jdk.incubator.vector", gpu)
        self.assertIn("jdk.incubator.vector", java_command([], "cpu-simd"))

    def test_timing_cannot_use_cumulative_epoch_target_counts(self):
        report = self.report(); report["phase"] = "timing"; report["diagnostics"] = None
        report["configuration"] = {"supervised_tokens_per_update": 4}
        report["samples"] = [{"step_ns": 1000, "supervised_tokens": 4, "supervised_tokens_per_second": 4e6, "loss": 1.} for _ in range(3)]
        validate_report(report, "metal-throughput", "timing", 2, "a" * 64)
        report["samples"][1].update(supervised_tokens=8, supervised_tokens_per_second=8e6)
        with self.assertRaises(ValueError): validate_report(report, "metal-throughput", "timing", 2, "a" * 64)
