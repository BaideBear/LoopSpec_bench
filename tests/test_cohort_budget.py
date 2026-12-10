from unittest import TestCase

from bench.recurrent.cohort_budget import plan_cohorts


class CohortBudgetTests(TestCase):
    def test_top_marginal_requests_get_the_extra_block(self):
        plan = plan_cohorts([0.55, 0.95, 0.70, 0.90], extra_blocks=2)
        self.assertEqual(plan.long, (1, 3))
        self.assertEqual(plan.short, (0, 2))
        self.assertEqual(plan.extra_blocks, 2)
        self.assertAlmostEqual(plan.expected_extra_tokens, (0.95 + 0.90) * 16)

    def test_zero_budget_keeps_everyone_short(self):
        plan = plan_cohorts([0.9, 0.8], extra_blocks=0)
        self.assertEqual(plan.long, ())
        self.assertEqual(plan.short, (0, 1))

    def test_budget_larger_than_eligible_is_capped(self):
        plan = plan_cohorts([0.9, 0.7], extra_blocks=5)
        self.assertEqual(plan.long, (0, 1))
        self.assertEqual(plan.extra_blocks, 2)

    def test_short_remaining_requests_are_not_promoted(self):
        plan = plan_cohorts([0.99, 0.90], extra_blocks=2, remaining=[16, 64])
        self.assertEqual(plan.long, (1,))
        self.assertEqual(plan.short, (0,))

    def test_more_budget_never_removes_a_long_request(self):
        rates = [0.4, 0.9, 0.7, 0.8]
        previous = set()
        for budget in range(5):
            current = set(plan_cohorts(rates, budget).long)
            self.assertTrue(previous <= current)
            previous = current

    def test_invalid_rates_are_rejected(self):
        with self.assertRaises(ValueError):
            plan_cohorts([1.2], 1)
        with self.assertRaises(ValueError):
            plan_cohorts([0.5], -1)

    def test_measured_b8_rates_select_the_high_acceptance_requests(self):
        rates = [0.974, 0.803, 0.800, 0.765, 0.753, 0.762, 0.746, 0.702]
        plan = plan_cohorts(rates, extra_blocks=2)
        self.assertEqual(plan.long, (0, 1))
