import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from qualify_selected_readout import compare_values, tensors, validate_projection
from qualify_pretrained_finetuning import validate_reuse_identity


class SelectedReadoutReportTest(unittest.TestCase):
    def report(self, selected=True, phase="timing"):
        sample = {"supervised_tokens": 4, "processed_token_slots": 64, "projected_positions": 4 if selected else 64}
        return {"configuration": {"selected_targets": selected}, "samples": [sample], "diagnostics": sample}

    def test_projection_counts_bind_mode_without_changing_decoder_work(self):
        for selected in (False, True):
            for phase in ("timing", "diagnostics", "verify"):
                validate_projection(self.report(selected), selected, phase)
        with self.assertRaises(ValueError): validate_projection(self.report(), False, "timing")

    def test_cumulative_targets_wrong_work_and_dense_projection_in_selected_mode_fail(self):
        for field, value in (("supervised_tokens", 8), ("processed_token_slots", 4), ("projected_positions", 64), ("projected_positions", float("nan"))):
            report = self.report(); report["samples"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): validate_projection(report, True, "timing")

    def test_gradient_direction_and_nonfinite_gates_are_preserved(self):
        result = compare_values([1., 2., 3.], [1., 2., 3.], True)
        self.assertEqual(result["gradient_relative_l2"], 0); self.assertEqual(result["gradient_cosine"], 1)
        for values in ([float("nan"), 2., 3.], [1., 2.], [0., 0., 0.]):
            with self.assertRaises(ValueError): compare_values([1., 2., 3.], values, True)
        # Both vectors fit the absolute bound, but a zero/incorrect small gradient must still fail direction/L2.
        with self.assertRaises(ValueError): compare_values([1e-4, 2e-4], [0., 0.], True)
        with self.assertRaises(ValueError): compare_values([1e-4, 2e-4], [2e-4, 1e-4], True)

    def test_payload_checksums_offsets_shapes_and_trailing_values_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); raw = struct.pack("<ff", 1., -2.); (root/"values.f32").write_bytes(raw)
            description = {"file": "values.f32", "sha256": hashlib.sha256(raw).hexdigest(), "tensors": {"x": {"offset": 0, "elements": 2, "shape": [2]}}}
            self.assertEqual(list(tensors(root, description)["x"]), [1., -2.])
            for field, value in (("offset", 4), ("elements", 1), ("shape", [3])):
                bad = json.loads(json.dumps(description)); bad["tensors"]["x"][field] = value
                with self.assertRaises(ValueError): tensors(root, bad)
            bad = json.loads(json.dumps(description)); bad["tensors"]["x"].update(elements=1, shape=[1])
            with self.assertRaises(ValueError): tensors(root, bad)
            (root/"values.f32").write_bytes(struct.pack("<ff", 1., -3.))
            with self.assertRaises(ValueError): tensors(root, description)

    def test_reused_qualification_cannot_change_readout_policy(self):
        identity = {"source_dirty": False, "artifact_sha256": {}, "consumer_class_sha256": {}, "dataset_sha256": "data", "manifest": {}}
        validate_reuse_identity(identity, identity, {"steps": 8}, {"steps": 8, "selected_targets": False})
        validate_reuse_identity(identity, identity, {"steps": 8, "selected_targets": True}, {"steps": 8, "selected_targets": True})
        for old, new in ((True, False), (False, True)):
            with self.assertRaises(ValueError): validate_reuse_identity(identity, identity, {"steps": 8, "selected_targets": old}, {"steps": 8, "selected_targets": new})


if __name__ == "__main__": unittest.main()
