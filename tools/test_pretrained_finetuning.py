from benchmark_support import DYNAMISGPU_VERSION
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from qualify_pretrained_finetuning import CONSUMER_CLASSES, digest, java_command, load_baseline, reference_interpreter, snapshot_baseline, validate_report, validate_reuse_identity


class PretrainedFineTuningReportTest(unittest.TestCase):
    def baseline(self, root):
        classes = root / CONSUMER_CLASSES; classes.mkdir(parents=True)
        name = str(CONSUMER_CLASSES / "Example.class"); (root / name).write_bytes(b"consumer")
        jar = root / "training.jar"; jar.write_bytes(b"baseline")
        report = {"accepted": True, "source_dirty": False, "consumer_class_sha256": {name: digest(root / name)},
                  "artifact_sha256": {str(jar): digest(jar)}, "dataset_sha256": "data", "manifest": {"revision": "model"}}
        summary = root / "summary.json"; summary.write_text(json.dumps(report))
        return report, summary, {"cpu-scalar": [classes, jar]}

    def test_baseline_snapshot_remains_isolated_after_candidate_install(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("qualify_pretrained_finetuning.ROOT", root):
                report, summary, paths = self.baseline(root)
                archive = root / "archive"; snapshot_baseline(summary, archive)
                paths["cpu-scalar"][1].write_bytes(b"candidate")
                selected, previous, hashes = load_baseline(archive, report, paths)
                self.assertEqual(selected["cpu-scalar"][1].read_bytes(), b"baseline")
                self.assertEqual(selected["cpu-scalar"][0], archive / "classes")
                self.assertEqual(previous, report)
                self.assertEqual(len(hashes), 2)
                with self.assertRaises(ValueError): snapshot_baseline(summary, root / "bad-snapshot")
                self.assertFalse((root / "bad-snapshot").exists())

    def test_baseline_rejects_changed_consumer_data_model_or_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("qualify_pretrained_finetuning.ROOT", root):
                report, summary, paths = self.baseline(root)
                archive = root / "archive"; snapshot_baseline(summary, archive)
                for field in ("consumer_class_sha256", "dataset_sha256", "manifest"):
                    changed = copy.deepcopy(report); changed[field] = "changed"
                    with self.assertRaises(ValueError): load_baseline(archive, changed, paths)
                (archive / "training.jar").write_bytes(b"wrong archive")
                with self.assertRaises(ValueError): load_baseline(archive, report, paths)

    def test_baseline_requires_accepted_clean_source_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("qualify_pretrained_finetuning.ROOT", root):
                report, summary, paths = self.baseline(root)
                for field, value in (("accepted", False), ("source_dirty", True)):
                    changed = copy.deepcopy(report); changed[field] = value; summary.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError): snapshot_baseline(summary, root / "archive")
                    self.assertFalse((root / "archive").exists())
                summary.write_text(json.dumps(report)); snapshot_baseline(summary, root / "archive")
                with self.assertRaises(FileExistsError): snapshot_baseline(summary, root / "archive")

    def test_reference_launcher_preserves_virtual_environment_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = Path(directory) / "venv"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True, capture_output=True)
            command = reference_interpreter(environment / "bin/python")
            prefix = subprocess.check_output([command, "-c", "import sys; print(sys.prefix)"], text=True).strip()
            self.assertEqual(Path(prefix).resolve(), environment.resolve())

    def test_reuse_rejects_artifact_class_data_or_recipe_drift(self):
        identity = {"source_dirty": False, "artifact_sha256": {"artifact": "a"}, "consumer_class_sha256": {"class": "b"}, "dataset_sha256": "c", "manifest": {"revision": "d"}}
        validate_reuse_identity(identity, identity, {"steps": 8}, {"steps": 8})
        for key in ("artifact_sha256", "consumer_class_sha256", "dataset_sha256", "manifest", "source_dirty"):
            changed = copy.deepcopy(identity)
            changed[key] = True if key == "source_dirty" else ({"changed": "x"} if isinstance(changed[key], dict) else "changed")
            with self.assertRaises(ValueError): validate_reuse_identity(changed, identity, {"steps": 8}, {"steps": 8})
        with self.assertRaises(ValueError): validate_reuse_identity(identity, identity, {"steps": 4}, {"steps": 8})
    def report(self):
        metrics = {"loss": 2., "perplexity": math.exp(2), "supervised_tokens": 4}
        qualification = {key: True for key in ("frozen_base_unchanged", "frozen_gradients_absent", "byte_identical_resume", "adapter_reload", "merge_parity", "bit_exact_unmerge", "cross_provider_cpu_adapter_reload")}
        qualification.update(training_before=metrics, training_after={**metrics, "loss": 1.}, validation_before=metrics, validation_after=metrics)
        return {"schema": 1, "accepted": True, "provider": "dynamis-gpu-throughput", "phase": "verify", "checkpoint_blocks": 2,
                "simd": False, "prepared_sha256": "a" * 64, "cpu_backend_present": False, "vectrix": "5.0.0", "dynamisgpu": DYNAMISGPU_VERSION,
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
