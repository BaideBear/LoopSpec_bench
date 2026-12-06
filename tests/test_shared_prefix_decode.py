from unittest import TestCase

from bench.recurrent.shared_prefix_decode import pair_plan, split_stride
from bench.recurrent.sglang_compat import DecodeRow


def row(request, path):
    return DecodeRow(request, 1, len(path) - 1, tuple(path))


class SharedPrefixPlanTests(TestCase):
    def test_pairs_nonadjacent_queries_without_reordering_output(self):
        path = tuple(range(1, 98))
        rows = [row("a", path + (1000,)), row("b", path + (2000,)),
                row("a", path + (1001,)), row("b", path + (2001,))]
        plan = pair_plan(rows)
        self.assertEqual(plan, [(0, 2, 97, split_stride(98)),
                                (1, 3, 97, split_stride(98))])

    def test_different_requests_and_equal_tokens_never_establish_shared_kv(self):
        path = tuple(range(1, 100))
        self.assertIsNone(pair_plan([row("a", path), row("b", path)]))
        self.assertIsNone(pair_plan([row("a", path), row("a", (999,) + path[1:])]))

    def test_equal_first_slot_does_not_hide_divergent_prefix(self):
        path = tuple(range(1, 100))
        self.assertIsNone(pair_plan([row("a", path), row("a", path[:63] + (999,) + path[64:])]))

    def test_split_geometry_boundary_forces_native_fallback(self):
        path = tuple(range(1, 129))
        self.assertNotEqual(split_stride(128), split_stride(129))
        self.assertIsNone(pair_plan([row("a", path), row("a", path + (1000,))]))

    def test_singletons_are_covered_once_when_a_pair_exists(self):
        path = tuple(range(1, 100))
        plan = pair_plan([row("a", path), row("a", path[:-1] + (1000,)), row("b", (2000,))])
        indices = [q for first, second, _, _ in plan for q in (first, second) if q >= 0]
        self.assertEqual(sorted(indices), [0, 1, 2])

    def test_rejects_inconsistent_length(self):
        with self.assertRaises(ValueError):
            pair_plan([DecodeRow("a", 1, 10, (1, 2))])
