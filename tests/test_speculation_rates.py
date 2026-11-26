import unittest

from scripts.summarize_speculation_audit import reduce_rows


class SpeculationRateTests(unittest.TestCase):
    def test_dual_prediction_verification_and_actual_start_have_distinct_denominators(self):
        metrics = dict(first_accept=70, first_reject=30, second_accept=18, second_reject=6,
            second_skip=6, audit_q1_readouts=150, audit_q2_readouts=120, audit_q2_proposals=42,
            audit_q1_branch_starts=140, audit_q2_branch_starts=35,
            audit_q2_full_comparisons=100, audit_q2_full_mismatches=20)
        row = dict(native_decode_metrics=metrics, reference_exact_match=True)
        result = reduce_rows("loopspec_x1_x2", [row])
        self.assertEqual(result["x1_failure_rate"], .3)
        self.assertEqual(result["x2_rescue_given_x1_miss"], .6)
        self.assertEqual(result["x2_prediction_failure_rate_all"], .2)
        self.assertEqual(result["x2_failure_given_verified"], .25)
        self.assertEqual(result["x2_start_given_readout"], 35 / 120)
        self.assertEqual(result["x2_distinct_given_readout"], 42 / 120)
        self.assertEqual(result["x2_verified_per_x1_verification"], 24 / 100)

    def test_zero_copy_length_is_not_the_copy_failure_count(self):
        metrics = dict(chain_verification_events=10, chain_acceptance_histogram={"0":7,"1":1,"2":2},
            audit_chain_compared_blocks=5, audit_chain_mismatched_blocks=2,
            audit_chain_token_comparisons=7, audit_chain_token_mismatches=2,
            chain_committed_tokens=15, chain_continues=7, chain_restarts=2)
        row = dict(native_decode_metrics=metrics, reference_exact_match=False)
        result = reduce_rows("copyloop", [row])
        self.assertEqual(result["mean_accepted_copy_length"], .5)
        self.assertEqual(result["mean_length_given_copy_comparison"], 1.)
        self.assertEqual(result["mean_length_given_positive"], 5 / 3)
        self.assertEqual(result["blocks_without_copy_comparison"], 5)
        self.assertEqual(result["copy_token_failure_rate"], 2 / 7)
        self.assertEqual(result["copy_block_failure_given_comparison"], 2 / 5)
        self.assertEqual(result["branch_restart_rate"], 2 / 9)
