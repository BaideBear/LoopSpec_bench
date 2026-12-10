from unittest import TestCase
from unittest.mock import patch

from scripts.report_h800_fixed_main import (
    aggregate, measurement_outcomes, reused_cells, sealed, verify_capacity_precheck, work_counters,
)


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

    def coverage_cell(self):
        rows = [self.row(0, 10, 5), self.row(1, 10, failure=True)]
        methods = aggregate(rows, ["loopspec", "loopspec_dual"], 2,
                            blocked={"loopspec_dual": {"signal": "KV_CAPACITY_PRECHECK"}})
        return dict(expected_groups=2, groups=2, methods=methods, terminal_published=True,
                    terminal_status="complete_with_failures",
                    terminal_receipt=dict(returncode=0, groups=2))

    def test_recorded_failures_finish_measurement_but_never_create_a_successful_tier(self):
        cell = self.coverage_cell()
        coverage = measurement_outcomes(cell)
        self.assertTrue(coverage["measurements_complete"])
        self.assertEqual(coverage["status"], "complete_with_declared_failures")
        self.assertEqual(coverage["arm_groups"], dict(
            successful=3, token_drift=0, classified_failure=1, capacity_precheck=2, missing=0))
        self.assertFalse(cell["methods"]["loopspec"]["tier_complete"])
        self.assertIsNone(cell["methods"]["loopspec"]["speedup"])
        self.assertIsNone(cell["methods"]["loopspec_dual"]["speedup"])

    def test_group_receipts_alone_do_not_prove_measurement_finished(self):
        cell = self.coverage_cell()
        cell["terminal_published"] = False
        result = measurement_outcomes(cell)
        self.assertTrue(result["all_planned_arm_outcomes_recorded"])
        self.assertFalse(result["measurements_complete"])
        self.assertEqual(result["status"], "awaiting_terminal_receipt")
        cell["terminal_published"] = True
        for change in (dict(returncode=-9, groups=2), dict(returncode=0, groups=1)):
            cell["terminal_receipt"] = change
            self.assertFalse(measurement_outcomes(cell)["measurements_complete"])
        cell["terminal_receipt"] = dict(returncode=0, groups=2)
        cell["terminal_status"] = "failed_before_full_result"
        self.assertFalse(measurement_outcomes(cell)["measurements_complete"])

    def test_missing_or_double_accounted_arms_cannot_be_called_finished(self):
        for modify in ("missing", "double", "zero_quota"):
            cell = self.coverage_cell()
            if modify == "missing":
                cell["methods"]["loopspec"]["failed_groups"] = 0
            elif modify == "double":
                cell["methods"]["loopspec"]["capacity_precheck"] = {"signal": "KV_CAPACITY_PRECHECK"}
            else:
                cell["expected_groups"] = 0
            result = measurement_outcomes(cell)
            self.assertFalse(result["measurements_complete"])
            self.assertFalse(result["all_planned_arm_outcomes_recorded"])

    def test_token_drift_is_reported_separately_from_incomplete_execution(self):
        cell = self.coverage_cell()
        cell["methods"]["loopspec"]["matched_groups"] = 0
        cell["terminal_status"] = "mismatch"
        cell["terminal_receipt"]["returncode"] = 1
        result = measurement_outcomes(cell)
        self.assertTrue(result["measurements_complete"])
        self.assertEqual(result["status"], "complete_with_token_drift")
        self.assertEqual(result["arm_groups"]["token_drift"], 1)

    def test_corrupted_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "payload"):
            sealed("binding.json", b'{"payload_sha256":"bad","gpu_uuid":"changed"}')

    def test_zero_requested_groups_is_not_a_completed_tier(self):
        for value in aggregate([], ["loopspec"], 0).values():
            self.assertFalse(value["tier_complete"])
            self.assertIsNone(value["speedup"])

    def test_contention_on_either_paired_arm_is_reported_without_discarding_frozen_groups(self):
        row = self.row(0, 10, 5)
        for timing in row["arms"].values():
            timing.update(foreign_gpu_pids_before=[], foreign_gpu_pids_after=[])
        quiet = aggregate([row], ["loopspec"], 1)["loopspec"]
        self.assertFalse(quiet["contention_risk"])
        self.assertEqual(quiet["missing_gpu_process_observations"], [])
        row["arms"]["ar"]["foreign_gpu_pids_after"] = [1234]
        busy = aggregate([row], ["loopspec"], 1)["loopspec"]
        self.assertEqual(busy["speedup"], 2)
        self.assertTrue(busy["tier_complete"])
        self.assertTrue(busy["contention_risk"])
        self.assertEqual(busy["observed_external_gpu_processes"],
                         [dict(slot=0, arm="ar", before=[], after=[1234])])
        del row["arms"]["loopspec"]["foreign_gpu_pids_before"]
        incomplete = aggregate([row], ["loopspec"], 1)["loopspec"]
        self.assertEqual(incomplete["missing_gpu_process_observations"],
                         [dict(slot=0, arm="loopspec")])

    def test_work_counters_are_token_weighted_and_missing_evidence_stays_unknown(self):
        timings = [
            dict(decoded_tokens=2, loop_steps=32, loop_rows=64,
                 physical_readout=dict(coda_rows=10, vocabulary_rows=4, requested_rows=4)),
            dict(decoded_tokens=6, loop_steps=32, loop_rows=192,
                 physical_readout=dict(coda_rows=6, vocabulary_rows=6, requested_rows=6)),
        ]
        work = work_counters(timings, 32)
        self.assertEqual(work["gamma"], 4)
        self.assertEqual(work["loop_rows_per_decoded_token"], 32)
        self.assertEqual(work["readout_rows_per_decoded_token"]["coda_rows"], 2)
        self.assertEqual(work["readout_rows_per_decoded_token"]["vocabulary_rows"], 1.25)
        del timings[1]["physical_readout"]["coda_rows"]
        work = work_counters(timings, 32)
        self.assertIsNone(work["readout_rows"]["coda_rows"])
        self.assertIsNone(work["readout_rows_per_decoded_token"]["coda_rows"])
        for name in ("gamma", "decoded_tokens", "loop_rows_per_decoded_token"):
            self.assertIsNone(work_counters([], 32)[name])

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
