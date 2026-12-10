from unittest import TestCase

from bench.recurrent.draft_portfolio import (
    COPY_SURVIVAL, copy_length, copy_survival, expected_copy_tokens,
)


class DraftPortfolioTests(TestCase):
    def test_survival_priors_are_monotone(self):
        for width, row in COPY_SURVIVAL.items():
            self.assertEqual(len(row), 8)
            self.assertTrue(all(a >= b for a, b in zip(row, row[1:])), width)
            self.assertTrue(all(0 <= value <= 1 for value in row), width)
            self.assertEqual(copy_survival(width, 0), 0.0)
            self.assertEqual(copy_survival(width, 9), 0.0)

    def test_expected_tokens_are_the_survival_sum(self):
        self.assertAlmostEqual(expected_copy_tokens(4, 4), sum(COPY_SURVIVAL[4][:4]))
        self.assertEqual(expected_copy_tokens(4, 0), 0.0)
        with self.assertRaises(ValueError):
            expected_copy_tokens(4, -1)

    def test_length_uses_match_width_and_row_price(self):
        self.assertEqual({w: copy_length(w, 0.25) for w in (4, 3, 2, 1)}, {4: 8, 3: 3, 2: 2, 1: 1})
        self.assertEqual({w: copy_length(w, 0.5) for w in (4, 3, 2, 1)}, {4: 5, 3: 1, 2: 1, 1: 0})
        self.assertEqual(copy_length(0, 0.25), 0)

    def test_length_is_non_increasing_in_price(self):
        for width in (1, 2, 3, 4):
            lengths = [copy_length(width, price / 20) for price in range(0, 19)]
            self.assertEqual(lengths, sorted(lengths, reverse=True), (width, lengths))

    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            copy_length(4, -0.1)
        with self.assertRaises(ValueError):
            copy_length(4, 0.2, 0)
        with self.assertRaises(ValueError):
            copy_length(4, 0.2, 9)
