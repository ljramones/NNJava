"""Portable checks of the per-tier Q4-FP16-LONG runner; no GPU, models or Java needed."""
from pathlib import Path
import unittest

from verify_q4_fp16_long import COMPARED_LOGITS, FIXED, GGUF_SHA256, TIERS, check, command, runs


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
        self.assertEqual(runs(["exact"]), [("exact", "paged-fp16"), ("exact", "paged-fp16-replay")])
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
    def test_each_tier_is_checked_against_its_own_reference_gate_and_attention_path(self):
        for tier in TIERS:
            row = check(tier, "paged-fp16", report(tier))
            self.assertTrue(row["passed"])
            self.assertEqual(row["precision_matched_reference"], tier == "exact")
        self.assertEqual(check("throughput", "paged-fp16", report("throughput"))["relative_gate_violations"], 54)

    def test_replay_coverage_is_stated_and_checked_per_tier(self):
        # The exact tier decodes with C2.4, whose recorded steps bake the key count: a fresh recording per step, no replay.
        exact = check("exact", "paged-fp16-replay", report("exact", "paged-fp16-replay"))
        self.assertIn("no replay coverage", exact["replay"])
        throughput = check("throughput", "paged-fp16-replay", report("throughput", "paged-fp16-replay"))
        self.assertEqual(throughput["replay"], "recorded per page domain and replayed")
        self.assertIsNone(check("exact", "paged-fp16", report("exact"))["replay"])
        reused = report("exact", "paged-fp16-replay"); reused["cases"][0]["recordings"] = 2
        with self.assertRaisesRegex(ValueError, "fresh recording per decode step"):
            check("exact", "paged-fp16-replay", reused)
        unreplayed = report("throughput", "paged-fp16-replay"); unreplayed["cases"][0]["recordings"] = 39
        with self.assertRaisesRegex(ValueError, "expected recordings replayed"):
            check("throughput", "paged-fp16-replay", unreplayed)
        legacy = report("exact"); legacy["cases"][0]["diagnostics"]["native"]["executed"]["dispatch_label:attention.decode"] = 1170
        with self.assertRaisesRegex(ValueError, "C2.4 decode attention only"):
            check("exact", "paged-fp16", legacy)

    def test_mismatched_reports_are_rejected(self):
        def broken(tier, change):
            value = report(tier)
            change(value)
            with self.assertRaises(ValueError):
                check(tier, "paged-fp16", value)
        # The precision-matched reference cannot serve the throughput tier, nor the FP32 oracle the exact tier.
        broken("throughput", lambda r: r.update(reference_metadata_sha256=TIERS["exact"]["reference_sha256"]))
        broken("exact", lambda r: r.update(reference_metadata_sha256=TIERS["throughput"]["reference_sha256"]))
        broken("exact", lambda r: r.update(dynamisgpu_reproducible=False))
        broken("throughput", lambda r: r.update(acceptance_gate="fp16-relative"))
        broken("exact", lambda r: r["cases"][0]["correctness"].update(relative_gate_violations=1))
        broken("throughput", lambda r: r["cases"][0]["correctness"].update(maximum_absolute_error=.0501))
        broken("throughput", lambda r: r["cases"][0]["correctness"].update(compared_logits=COMPARED_LOGITS - 1))
        broken("throughput", lambda r: r.update(weight_sha256="0" * 64))
        # Attention kernel evidence: FP16-P matrix prefill for throughput, portable FP32-P prefill only for exact.
        broken("throughput", lambda r: r["cases"][0]["diagnostics"]["native"].update(executed={"dispatches": 1}))
        broken("exact", lambda r: r["cases"][0]["diagnostics"]["native"]["executed"].update(
            {"dispatch_label:attention.flash.simdgroup": 1}))
        with self.assertRaises(ValueError):
            check("exact", "paged-fp16-replay", report("exact"))

    def test_only_the_exact_tier_runs_in_reproducible_mode(self):
        paths = [Path("a.jar"), Path("b.jar")]
        for tier in TIERS:
            line = command(tier, "paged-fp16-replay", Path("/fixtures"), Path("/out.json"), paths, "4g")
            self.assertEqual("-Ddynamisgpu.reproducible=true" in line, tier == "exact")
            self.assertEqual(line[line.index("--reference") + 1], str(Path("/fixtures") / TIERS[tier]["reference"]))
            self.assertEqual(line[line.index("--provider") + 1], "dynamis-gpu-throughput")
            self.assertEqual(line[line.index("--phase") + 1], "diagnostics")
        self.assertEqual(TIERS["throughput"]["bound"], .050)


if __name__ == "__main__":
    unittest.main()
