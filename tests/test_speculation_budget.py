from unittest import TestCase

from bench.recurrent.speculation_budget import LoadBudget


class LoadBudgetTests(TestCase):
    def test_copy_price_tiers(self):
        budget = LoadBudget()
        self.assertEqual([budget.copy_price(n) for n in (1, 8, 16, 32, 64)],
                         [0.10, 0.10, 0.25, 0.50, 0.50])

    def test_block_depth_shrinks_with_concurrency(self):
        budget = LoadBudget()
        self.assertEqual([budget.block_depth(n) for n in (1, 4, 5, 8, 16)], [2, 2, 1, 1, 1])

    def test_copy_length_uses_the_same_price(self):
        budget = LoadBudget()
        self.assertGreaterEqual(budget.copy_length(4, 1), budget.copy_length(4, 64))
        self.assertEqual(budget.copy_length(1, 64), 0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            LoadBudget().copy_price(0)
        with self.assertRaises(ValueError):
            LoadBudget(block_breakpoints=((4, 0), (float("inf"), 1)))
        with self.assertRaises(ValueError):
            LoadBudget(copy_breakpoints=((32, 0.5), (16, 0.1)))
