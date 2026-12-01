from itertools import combinations, product
from unittest import TestCase

from scripts.plan_huginn_packloop_grid import SyntheticShape, panel_grid


class HuginnPackLoopGridTests(TestCase):
    def test_independent_grid_preserves_every_active_count_and_actual_slot_envelope(self):
        prompts = [(2, 3, 4, 28), (5, 8, 11, 17), (2, 19, 20, 21)]
        grid = panel_grid("independent", prompts, batch=4, decode_positions=5, width=8)
        self.assertEqual(grid["logical_slots"], 62 + 4 * 13)
        self.assertEqual((grid["min_context"], grid["max_context"]), (2, 33))
        for count in range(1, 5):
            points = [p for p in grid["grid"] if p["active"] == count]
            realized = [tuple(p + g for p, g in zip(rows, progress, strict=True))
                        for row in prompts for rows in combinations(row, count)
                        for progress in product(range(6), repeat=count)]
            self.assertEqual(min(sum(p["contexts"]) for p in points), min(map(sum, realized)))
            self.assertEqual(max(sum(p["contexts"]) for p in points), max(map(sum, realized)))
            self.assertEqual(min(max(p["contexts"]) for p in points), min(map(max, realized)))
            self.assertEqual(max(max(p["contexts"]) for p in points), max(map(max, realized)))
            self.assertTrue(all(p["shared_prompt_length"] == 0 for p in points))
            self.assertTrue(all(p["logical_slots"] <= grid["logical_slots"] for p in points))

    def test_historical_grid_keeps_common_prompt_but_separate_decode_history(self):
        grid = panel_grid("historical", [(2,) * 4, (15,) * 4], batch=4, decode_positions=5, width=8)
        self.assertEqual(grid["logical_slots"], 15 + 4 * 13)
        self.assertEqual((grid["min_context"], grid["max_context"]), (2, 20))
        self.assertEqual({point["active"] for point in grid["grid"]}, {1, 2, 3, 4})
        self.assertTrue(any(p["contexts"] == (15, 16, 18, 20) for p in grid["grid"]))
        self.assertTrue(all(p["shared_prompt_length"] in (2, 8, 15) for p in grid["grid"]))
        with self.assertRaisesRegex(ValueError, "duplicated prompt"):
            panel_grid("historical", [(2, 3)], batch=2, decode_positions=5, width=8)

    def test_synthetic_address_paths_reserve_width_and_only_share_prompt_slots(self):
        independent = SyntheticShape((2, 6, 6), 0)
        shared = SyntheticShape((2, 6, 6), 2)
        capacity = 40
        for shape in (independent, shared):
            for loop in (0, 31):
                wide = list(shape.paths(capacity, loop, 8))
                narrow = list(shape.paths(capacity, loop, 3))
                owners, writes = set(), set()
                self.assertEqual(tuple(len(prefix) for prefix, _ in wide), shape.contexts)
                for (prefix, write), (same_prefix, short) in zip(wide, narrow, strict=True):
                    self.assertEqual((prefix, write[:3]), (same_prefix, short))
                    private = prefix[shape.shared_prompt_length:]
                    self.assertFalse(set(private) & owners)
                    owners.update(prefix)
                    self.assertFalse(set(write) & writes)
                    writes.update(write)
                self.assertFalse(owners & writes)
                self.assertGreater(min(owners | writes), loop * capacity)
                self.assertLessEqual(max(owners | writes), (loop + 1) * capacity)
        with self.assertRaisesRegex(ValueError, "outside"):
            list(independent.paths(37, 0, 3))
