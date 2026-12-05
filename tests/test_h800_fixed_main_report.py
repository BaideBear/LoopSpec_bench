from unittest import TestCase

from scripts.report_h800_fixed_main import aggregate, sealed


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
