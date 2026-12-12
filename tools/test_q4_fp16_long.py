"""Portable checks of the per-tier Q4-FP16-LONG runner; no GPU, models or Java needed."""
from array import array
import json
from pathlib import Path
import tempfile
import unittest

from verify_q4_fp16_long import (COMPARED_LOGITS, EXACT_CASE, EXACT_ROWS, FIXED, GGUF_SHA256, POLICIES, TIERS, TORCH_TOLERANCE,
                                 check, check_twin, command, compare_logits, gate_command, runs, torch_tolerance, twin_command)


def report(tier, policy="paged-fp16"):
    exact = tier == "exact"
    labels = ({"dispatch_label:attention.flash": 30, "dispatch_label:attention.decode.v2": 1170,
               "dispatch_label:attention.combine.v2": 1170} if exact else
              {"dispatch_label:attention.flash.simdgroup": 30, "dispatch_label:attention.decode": 1170})
    return {"provider": "dynamis-gpu-throughput", "policy": policy, "phase": "diagnostics",
            "dynamisgpu_reproducible": exact, "acceptance_tier": tier, "acceptance_gate": TIERS[tier]["gate"],
            "reference_precision_matched": exact, "reference_metadata_sha256": TIERS[tier]["reference_sha256"],
            "reference_logits_sha256": "logits", "weight_sha256": GGUF_SHA256,
            "cases": [{"prompt_tokens": 512, "recordings": (39 if exact else 2) if policy.endswith("-replay") else 0,
                       "replay_runs": 39 if policy.endswith("-replay") else 0,
                       "correctness": {"passed": True, "greedy_ids_match": True, "compared_logits": COMPARED_LOGITS,
                                       "maximum_absolute_error": .0342 if exact else .0397, "rms_error": .004,
                                       "maximum_absolute_bound": None if exact else .050,
                                       "relative_gate_violations": 0 if exact else 54,
                                       "first_relative_gate_violation": None, "fp32_gate_violations": 1000},
                       "diagnostics": {"native": {"executed": dict(labels, dispatches=5000)}}}]}


def fixed_report():
    value = report("throughput", "fp32")
    value["acceptance_gate"] = FIXED["gate"]
    correctness = value["cases"][0]["correctness"]
    correctness.update(maximum_absolute_error=.042257, maximum_absolute_bound=FIXED["bound"], relative_gate_violations=18)
    value["cases"][0]["diagnostics"]["native"]["executed"] = {"dispatches": 72470}   # generic products, no fused attention
    return value


class FixedKvTest(unittest.TestCase):
    def test_fixed_kv_runs_with_the_throughput_tier_under_its_own_bound(self):
        self.assertIn(("throughput", "fp32"), runs(["throughput", "exact"]))
        self.assertNotIn(("exact", "fp32"), runs(["throughput", "exact"]))
        # The exact tier runs no reference worker: its twin trajectories and gate run instead.
        self.assertEqual(runs(["exact"]), [])
        row = check("throughput", "fp32", fixed_report())
        self.assertTrue(row["passed"])
        self.assertEqual((row["gate"], row["relative_gate_violations"]), ("throughput-q4-fixed-bound", 18))

    def test_fixed_kv_rejects_the_paged_gate_a_fused_attention_kernel_or_an_error_above_the_bound(self):
        for change in (lambda r: r.update(acceptance_gate=TIERS["throughput"]["gate"]),
                       lambda r: r["cases"][0]["diagnostics"]["native"]["executed"].update({"dispatch_label:attention.decode": 1}),
                       lambda r: r["cases"][0]["correctness"].update(maximum_absolute_error=.0481)):
            value = fixed_report()
            change(value)
            with self.assertRaises(ValueError):
                check("throughput", "fp32", value)
        with self.assertRaises(ValueError):
            check("exact", "fp32", fixed_report())


class TierGateTest(unittest.TestCase):
    def test_the_throughput_tier_is_checked_against_its_reference_gate_and_attention_path(self):
        row = check("throughput", "paged-fp16", report("throughput"))
        self.assertTrue(row["passed"])
        self.assertFalse(row["precision_matched_reference"])
        self.assertEqual(row["relative_gate_violations"], 54)
        # The exact tier's gate is the twin; a reference worker report cannot pass it.
        with self.assertRaisesRegex(ValueError, "the exact tier's gate is the twin"):
            check("exact", "paged-fp16", report("exact"))

    def test_throughput_replay_coverage_is_stated_and_checked(self):
        throughput = check("throughput", "paged-fp16-replay", report("throughput", "paged-fp16-replay"))
        self.assertEqual(throughput["replay"], "recorded per page domain and replayed")
        unreplayed = report("throughput", "paged-fp16-replay"); unreplayed["cases"][0]["recordings"] = 39
        with self.assertRaisesRegex(ValueError, "expected recordings replayed"):
            check("throughput", "paged-fp16-replay", unreplayed)

    def test_mismatched_reports_are_rejected(self):
        def broken(change):
            value = report("throughput")
            change(value)
            with self.assertRaises(ValueError):
                check("throughput", "paged-fp16", value)
        # The precision-matched reference cannot serve the throughput tier, nor reproducible mode.
        broken(lambda r: r.update(reference_metadata_sha256=TIERS["exact"]["reference_sha256"]))
        broken(lambda r: r.update(dynamisgpu_reproducible=True))
        broken(lambda r: r.update(acceptance_gate="fp16-relative"))
        broken(lambda r: r["cases"][0]["correctness"].update(maximum_absolute_error=.0501))
        broken(lambda r: r["cases"][0]["correctness"].update(compared_logits=COMPARED_LOGITS - 1))
        broken(lambda r: r.update(weight_sha256="0" * 64))
        # Attention kernel evidence: the FP16-P matrix prefill for throughput.
        broken(lambda r: r["cases"][0]["diagnostics"]["native"].update(executed={"dispatches": 1}))

    def test_only_the_exact_tier_runs_in_reproducible_mode_and_it_runs_the_twin(self):
        paths = [Path("a.jar"), Path("b.jar")]
        line = command("throughput", "paged-fp16-replay", Path("/fixtures"), Path("/out.json"), paths, "4g")
        self.assertNotIn("-Ddynamisgpu.reproducible=true", line)
        self.assertEqual(line[line.index("--reference") + 1], str(Path("/fixtures") / TIERS["throughput"]["reference"]))
        self.assertEqual(line[line.index("--provider") + 1], "dynamis-gpu-throughput")
        self.assertEqual(line[line.index("--phase") + 1], "diagnostics")
        with self.assertRaises(ValueError):
            command("exact", "paged-fp16", Path("/fixtures"), Path("/out.json"), paths, "4g")
        for policy in POLICIES:
            twin = twin_command(policy, Path("/fixtures"), Path("/dumps"), paths, "4g")
            self.assertIn("-Ddynamisgpu.reproducible=true", twin)
            self.assertIn(f"-Dnnjava.twin.policy={policy}", twin)
            self.assertEqual(twin[-4:], ["org.dynamisengine.nn.bench.ExactTierGpuLogits", "/fixtures", "/dumps", EXACT_CASE])
        gate = gate_command(Path("/fixtures"), Path("/result.json"), Path("/dumps"), paths, "4g")
        self.assertNotIn("-Ddynamisgpu.reproducible=true", gate)
        self.assertEqual(gate[-4:], ["org.dynamisengine.nn.bench.ExactTierGate", "/fixtures", "/result.json", "/dumps"])
        self.assertEqual(TIERS["throughput"]["bound"], .050)


def twin_item(policy, **changes):
    item = {"name": "metal-prompt0512" + ("-replay" if policy.endswith("-replay") else ""), "backend": "METAL", "policy": policy,
            "passed": True, "rows": EXACT_ROWS, "identical_rows": EXACT_ROWS, "first_difference": None, "route_failures": [],
            "greedy_failures": [], "routes": "  pass 0 (512 rows, 512 keys): flash(1 range)+TILED\n", "lowest_silu_input": -25.9,
            "silu_gap_inputs": 0, "twin_seconds": 2.5, "device": "METAL:metal:0", "c24_kernels": "METAL", "prompt_tokens": 512,
            "append_tokens": 0, "decodes": EXACT_ROWS - 1, "gguf_sha256": GGUF_SHA256, "dynamisgpu_reproducible": True,
            "recordings": EXACT_ROWS - 1 if policy.endswith("-replay") else 0, "replay_runs": EXACT_ROWS - 1 if policy.endswith("-replay") else 0,
            "gpu_ids_equal_reference_ids": True}
    item.update(changes)
    return item


class ExactTierTwinGateTest(unittest.TestCase):
    def result(self, items, passed=None):
        directory = Path(tempfile.mkdtemp())
        path = directory / "exact-tier-twin.json"
        passed = all(i["passed"] for i in items) if passed is None else passed
        path.write_text(json.dumps({"schema": 1, "gate": TIERS["exact"]["gate"], "passed": passed, "results": items}))
        return path

    def test_the_twin_gate_decides_the_exact_tier(self):
        rows = check_twin(self.result([twin_item(p) for p in POLICIES]), 0, "gate.log")
        self.assertEqual([r["policy"] for r in rows], list(POLICIES))
        self.assertTrue(all(r["passed"] and r["identical_rows"] == EXACT_ROWS for r in rows))
        self.assertIn("no replay coverage", rows[1]["replay"])

    def test_a_missing_result_is_its_own_error_never_a_pass_or_a_difference(self):
        with self.assertRaisesRegex(ValueError, "wrote no result") as raised:
            check_twin(Path(tempfile.mkdtemp()) / "exact-tier-twin.json", None, "gate.log")
        self.assertNotIn("differ", str(raised.exception))
        with self.assertRaisesRegex(ValueError, "wrote no result"):
            check_twin(Path(tempfile.mkdtemp()) / "exact-tier-twin.json", 0, "gate.log")

    def test_a_difference_names_its_first_row(self):
        failed = twin_item("paged-fp16", passed=False, identical_rows=EXACT_ROWS - 3, route_failures=[],
                           first_difference={"row": 37, "differing_logits": 12, "max_abs": 1.9e-6, "first_logit": 4410}, silu_gap_inputs=2)
        with self.assertRaisesRegex(ValueError, "twin byte gate failed .37 / 40 rows identical.: first differing row 37: 12 logits.*"
                                                "2 SiLU inputs in the documented subnormal gap"):
            check_twin(self.result([failed, twin_item("paged-fp16-replay")]), 1, "gate.log")

    def test_inconsistent_or_incomplete_results_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "contradicts"):
            check_twin(self.result([twin_item(p) for p in POLICIES]), 1, "gate.log")
        with self.assertRaisesRegex(ValueError, "no trajectory for this policy"):
            check_twin(self.result([twin_item("paged-fp16")]), 0, "gate.log")
        with self.assertRaisesRegex(ValueError, "fresh recording per decode step"):
            check_twin(self.result([twin_item("paged-fp16"), twin_item("paged-fp16-replay", recordings=2)]), 0, "gate.log")
        with self.assertRaisesRegex(ValueError, "reproducible mode or on other weights"):
            check_twin(self.result([twin_item("paged-fp16", gguf_sha256="0" * 64), twin_item("paged-fp16-replay")]), 0, "gate.log")
        with self.assertRaisesRegex(ValueError, "512-token case"):
            check_twin(self.result([twin_item("paged-fp16", rows=17, identical_rows=17), twin_item("paged-fp16-replay")]), 0, "gate.log")


class TorchToleranceTest(unittest.TestCase):
    def test_the_thresholds_are_expresso_inference_llama_cpp_gate(self):
        self.assertEqual(TORCH_TOLERANCE, {"max_abs": 1.0, "rms": .15, "kl_nats": .01, "top": 5})
        a = [0.1 * i for i in range(64)]
        same = compare_logits(a, a)
        self.assertTrue(same["passed"] and same["top1_match"])
        self.assertAlmostEqual(same["kl_nats"], 0, places=12)
        swapped = a[:-2] + [a[-1], a[-2]]   # top-1 moves to rank 2: still within each other's top 5
        self.assertTrue(compare_logits(a, swapped)["passed"])
        self.assertFalse(compare_logits(a, swapped)["top1_match"])
        self.assertFalse(compare_logits(a, [x + (2 if i == 0 else 0) for i, x in enumerate(a)])["passed"])   # max abs 2 > 1

    def test_rows_compare_step_by_step_and_stop_where_the_ids_part(self):
        directory = Path(tempfile.mkdtemp())
        vocabulary, ids = 64, list(range(1, EXACT_ROWS + 1))
        (directory / "fp32-attention").mkdir()
        rows = [[0.01 * ((i * 7 + s) % vocabulary) for i in range(vocabulary)] for s in range(EXACT_ROWS)]
        table = array("f", [x for row in rows for x in row])
        (directory / "fp32-attention/benchmark-logits.f32").write_bytes(table.tobytes())
        (directory / TIERS["throughput"]["reference"]).write_text(json.dumps({"reference": {"logits_file": "benchmark-logits.f32"},
            "cases": [{"prompt_tokens": 512, "ids": [5] * 512, "rows": list(range(EXACT_ROWS)), "generated_ids": ids}]}))
        trajectory = directory / "metal-prompt0512.json"
        (directory / "metal-prompt0512.f32").write_bytes(table.tobytes())
        trajectory.write_text(json.dumps({"prompt": [5] * 512, "fed": ids[:-1], "vocabulary": vocabulary}))
        result = torch_tolerance(directory, trajectory)
        self.assertTrue(result["passed"])
        self.assertEqual((result["aligned_steps"], result["top1_agreement"]), (EXACT_ROWS, EXACT_ROWS))
        trajectory.write_text(json.dumps({"prompt": [5] * 512, "fed": ids[:3] + [999] + ids[4:-1], "vocabulary": vocabulary}))
        parted = torch_tolerance(directory, trajectory)
        self.assertFalse(parted["passed"])
        self.assertEqual(parted["aligned_steps"], 4)


if __name__ == "__main__":
    unittest.main()
