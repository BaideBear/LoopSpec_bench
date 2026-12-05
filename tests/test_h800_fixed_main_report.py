from unittest import TestCase
from unittest.mock import patch

from scripts.report_h800_fixed_main import aggregate, reused_cells, sealed, verify_capacity_precheck


class FixedMainReportTests(TestCase):
    def row(self, slot, ar_seconds, method_seconds=None, failure=False):
        arms = dict(ar=dict(output_tokens=128, batch_seconds=ar_seconds))
        diffs = {}
        if method_seconds is not None:
            arms["loopspec"] = dict(output_tokens=128, batch_seconds=method_seconds)
            diffs["loopspec"] = [None]
        return dict(slot=slot, arms=arms, first_shared_ar_difference=diffs,
                    arm_failures={"loopspec": {"kind": "cuda_oom"}} if failure else {})

    def test_provisional_ratio_uses_same_groups_instead_of_an_unpaired_AR_aggregate(self):
        rows = [self.row(0, 10, 5), self.row(1, 100, failure=True)]
        method = aggregate(rows, ["loopspec"], 2)["loopspec"]
        self.assertEqual(method["provisional_speedup"], 2)
        self.assertIsNone(method["speedup"])
        self.assertFalse(method["tier_complete"])
        self.assertEqual((method["completed_groups"], method["failed_groups"]), (1, 1))

    def test_completed_rates_are_token_weighted_and_incomplete_groups_never_form_a_full_tier(self):
        rows = [self.row(0, 10, 5), self.row(1, 20, 5)]
        full = aggregate(rows, ["loopspec"], 2)["loopspec"]
        self.assertAlmostEqual(full["tokens_per_second"], 25.6)
        self.assertAlmostEqual(full["speedup"], 3)
        self.assertTrue(full["tier_complete"])
        self.assertIsNone(aggregate(rows, ["loopspec"], 3)["loopspec"]["speedup"])

    def test_capacity_failure_is_not_exported_as_zero_throughput_or_zero_speedup(self):
        method = aggregate([], ["loopspec"], 6,
                           blocked={"loopspec": {"signal": "KV_CAPACITY_PRECHECK"}})["loopspec"]
        self.assertIsNone(method["tokens_per_second"])
        self.assertIsNone(method["provisional_speedup"])
        self.assertEqual(method["capacity_precheck"]["signal"], "KV_CAPACITY_PRECHECK")

    def test_corrupted_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "payload"):
            sealed("binding.json", b'{"payload_sha256":"bad","gpu_uuid":"changed"}')

    def test_zero_requested_groups_is_not_a_completed_tier(self):
        for value in aggregate([], ["loopspec"], 0).values():
            self.assertFalse(value["tier_complete"])
            self.assertIsNone(value["speedup"])

    def old_row(self, slot, method="ar", *, matched=True):
        return dict(batch=1, slot=slot, method=method, output_tokens=128,
                    seconds=10 if method == "ar" else 5, matched_to_ar=matched)

    def reused(self, rows):
        with patch("scripts.report_h800_fixed_main.QUOTAS", {1: 2}):
            return reused_cells(dict(panel_complete=True), rows)[0]

    def test_reused_tier_requires_actual_paired_slots_and_matching_flags(self):
        rows = [self.old_row(i) for i in (0, 1)]
        rows += [self.old_row(i, "loopspec", matched=(i == 0)) for i in (0, 1)]
        tier = self.reused(rows)["methods"]["loopspec"]
        self.assertEqual(tier["matched_groups"], 1)
        self.assertFalse(tier["tier_complete"])
        self.assertIsNone(tier["speedup"])
        rows[-1] = self.old_row(2, "loopspec")
        tier = self.reused(rows)["methods"]["loopspec"]
        self.assertEqual(tier["completed_groups"], 1)
        self.assertEqual(tier["provisional_speedup"], 2)
        self.assertIsNone(tier["speedup"])

    def test_duplicate_reused_slot_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate reused AR"):
            self.reused([self.old_row(0), self.old_row(0)])
        with self.assertRaisesRegex(ValueError, "Duplicate reused method"):
            self.reused([self.old_row(0), self.old_row(0, "loopspec"),
                         self.old_row(0, "loopspec")])

    def test_capacity_receipt_is_recomputed_and_not_called_observed_oom(self):
        records, slots = {"r": ((1,) * 128, None)}, [("r",) * 64]
        from scripts.plan_forest_mixed64 import arm_specs
        from scripts.run_h800_fixed_main import baseline_cell
        original = dict(model="huginn-3.5b", draft=4, target_depth=32, batch=64,
            share_prompt_kv=False, arms=arm_specs("huginn-3.5b", 4, "load_joint16_quiet_metadata"))
        full = baseline_cell(original, 2, records, slots, 128)
        failure = dict(kind="capacity_precheck", signal="KV_CAPACITY_PRECHECK",
            theoretical_rows_per_request=2583, full_arena_kv_bytes=full["arena"]["kv_bytes"],
            physical_gpu_bytes=80 * 1024 ** 3, memory_fraction_static=.94)
        packet = dict(cost_cell=original, blocked_methods={"loopspec_dual": failure})
        job = dict(model="huginn-3.5b", draft=2)
        verify_capacity_precheck(packet, job, records, slots)
        failure["full_arena_kv_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "recomputation"):
            verify_capacity_precheck(packet, job, records, slots)
