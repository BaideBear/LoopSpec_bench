from unittest import TestCase

from scripts.plan_huginn_ragged_calibration import bounds, ragged_plan


class RaggedCalibrationTests(TestCase):
    prompts = [(10, 11, 12), (30,), (10, 11, 12), (12, 11, 10)]

    def test_only_equal_prompts_share_and_candidate_writes_do_not(self):
        plan = ragged_plan(self.prompts, 2, 3, share_identical_prompts=True)
        self.assertEqual(plan.capacity, 4 * 5 + 7)
        first, second, third, fourth = [plan.paths(row, 0, 3) for row in range(4)]
        self.assertEqual(first[0][:3], third[0][:3])
        self.assertNotEqual(first[0][:3], fourth[0][:3])
        writes = set().union(*(set(w) for _, w in (first, second, third, fourth)))
        self.assertEqual(len(writes), 12)
        self.assertTrue(all(not writes.intersection(prefix) for prefix, _ in (first, second, third, fourth)))
        for row, prompt in enumerate(self.prompts):
            prefix, wide = plan.paths(row, 31, 3)
            same_prefix, narrow = plan.paths(row, 31, 1)
            self.assertEqual((len(prefix), same_prefix, narrow), (len(prompt) + 2, prefix, wide[:1]))
            self.assertGreater(min(prefix), 31 * plan.capacity)
            self.assertLessEqual(max(wide), 32 * plan.capacity)

    def test_ragged_disjoint_path_geometry_keeps_exact_contexts(self):
        plan = ragged_plan(self.prompts, 127, 8, share_identical_prompts=False)
        visible = []
        for row, prompt in enumerate(self.prompts):
            prefix, writes = plan.paths(row, 0, 8)
            self.assertEqual(len(prefix), len(prompt) + 127)
            visible.extend((*prefix, *writes))
        self.assertEqual(sorted(visible), list(range(1, plan.capacity + 1)))
        estimate = bounds(self.prompts, 127, 8, ["a", "b", "a", "c"])
        self.assertEqual(estimate["max_context"], 130)
        self.assertLess(estimate["ragged_shared_kv_bytes"], estimate["ragged_unshared_kv_bytes"])
        self.assertLess(estimate["ragged_unshared_kv_bytes"], estimate["homogeneous_distinct_kv_bytes"])
        with self.assertRaisesRegex(ValueError, "outside"):
            plan.paths(0, 32, 1)
        with self.assertRaisesRegex(ValueError, "outside"):
            plan.paths(0, 0, 9)
