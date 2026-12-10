from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts.report_h800_available_depths import compare


class AvailableDepthTests(TestCase):
    def cell(self, draft, ar, method, rate, *, complete=True):
        def stats(tps):
            return dict(tier_complete=True, completed_groups=2, matched_groups=2,
                        tokens_per_second=tps, speedup=tps / ar)
        methods = dict(ar=stats(ar), loopfill=stats(5))
        methods[method] = stats(rate)
        if draft == 8:
            methods["forest_full"] = stats(12)
        return dict(model="huginn-3.5b", draft=draft, workload="independent", batch=1,
            key="d" + str(draft), gpu_uuid="gpu" + str(draft), execution_source="source",
            execution_coverage=dict(measurements_complete=complete),
            terminal_published=complete, groups=2, expected_groups=2, methods=methods)

    def run_compare(self, cells):
        with patch("scripts.report_h800_available_depths.QUOTAS", {1: 2}):
            return compare(cells)

    def test_strongest_reference_can_come_from_another_depth_and_its_device_is_preserved(self):
        result = self.run_compare([self.cell(2, 4, "loopspec", 11),
                                   self.cell(8, 3, "copyloop", 10)])
        point = result["points"][0]
        self.assertEqual(point["best_reference"]["draft"], 2)
        self.assertEqual(point["best_reference"]["paired_ar_speedup"], 11/4)
        p = point["prototypes"]["forest_full"]
        self.assertEqual(p["observed_ratio_to_best_reference"], 12/11)
        self.assertFalse(p["same_physical_gpu_as_best_reference"])
        self.assertEqual(point["pending_draft_labels"], [4])
        self.assertFalse(result["external_native_sota_claim"])

    def test_partial_success_or_missing_terminal_cannot_cherry_pick_a_fast_reference(self):
        older = self.cell(8, 3, "copyloop", 10)
        candidate = self.cell(2, 4, "loopspec", 100)
        candidate["methods"]["loopspec"]["completed_groups"] = 1
        self.assertEqual(self.run_compare([candidate, older])["points"][0]["best_reference"]["method"],
                         "copyloop")
        candidate = self.cell(2, 4, "loopspec", 100, complete=False)
        result = self.run_compare([candidate, older])
        self.assertEqual(result["points"][0]["pending_draft_labels"], [2, 4])
        self.assertEqual(result["points"][0]["best_reference"]["method"], "copyloop")

    def test_ar_is_a_real_reference_and_negative_prototype_gain_is_not_clamped(self):
        result = self.run_compare([self.cell(2, 20, "loopspec", 9),
                                   self.cell(8, 3, "copyloop", 10)])
        point = result["points"][0]
        self.assertEqual(point["best_reference"]["method"], "ar")
        self.assertEqual(point["prototypes"]["forest_full"]["observed_ratio_to_best_reference"], .6)

    def test_all_group_timings_without_verified_execution_terminal_remain_pending(self):
        previous = self.cell(8, 3, "copyloop", 10)
        for invalid in (False, None, "true"):
            faster = self.cell(4, 4, "loopspec", 100)
            faster["execution_coverage"]["measurements_complete"] = invalid
            result = self.run_compare([faster, previous])
            self.assertEqual(result["points"][0]["best_reference"]["method"], "copyloop")
            self.assertEqual(result["points"][0]["pending_draft_labels"], [2, 4])
        del faster["execution_coverage"]
        self.assertEqual(self.run_compare([faster, previous])["points"][0]
                         ["pending_draft_labels"], [2, 4])

    def test_mismatched_output_or_duplicate_tier_is_not_silently_accepted(self):
        old = self.cell(8, 3, "copyloop", 10)
        new = self.cell(2, 4, "loopspec", 100)
        new["methods"]["loopspec"]["matched_groups"] = 1
        self.assertEqual(self.run_compare([new, old])["points"][0]["best_reference"]["method"],
                         "copyloop")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_compare([new, deepcopy(new), old])
