from itertools import combinations, product
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest
from scripts.huginn_packloop_cost_surface import CostSurface, build_envelope_plan
from scripts.plan_huginn_packloop_grid import panel_grid


class HuginnPackLoopCostSurfaceTests(TestCase):
    independent = [(2, 3, 4, 28), (5, 8, 11, 17), (2, 19, 20, 21)]
    historical = [(2,) * 4, (9,) * 4, (15,) * 4]
    budget = 5

    def test_independent_geometry_reuses_every_existing_knot(self):
        surface = CostSurface("independent", self.independent, self.budget)
        existing = panel_grid("independent", self.independent, batch=4, decode_positions=self.budget, width=8)
        expected = {(tuple(p["contexts"]), p["shared_prompt_length"]) for p in existing["grid"]}
        self.assertEqual({(s.contexts, s.shared_prompt_length) for _, s in surface.points()}, expected)

    def test_all_small_frozen_subsets_and_progress_are_covered(self):
        for panel in ("independent", "historical"):
            rows = getattr(self, panel)
            surface = CostSurface(panel, rows, self.budget)
            knots = {key for key, _ in surface.points()}
            for row in rows:
                prefix = row[0] if panel == "historical" else 0
                for n in range(1, 5):
                    for active in set(combinations(row, n)):
                        for progress in product(range(self.budget + 1), repeat=n):
                            contexts = tuple(a + b for a, b in zip(active, progress, strict=True))
                            weights = dict(surface.weights(contexts, prefix))
                            self.assertLessEqual(weights.keys(), knots)
                            self.assertTrue(all(w > 0 for w in weights.values()))
                            self.assertAlmostEqual(sum(weights.values()), 1)
                            self.assertEqual(weights, dict(surface.weights(contexts[::-1], prefix)))

    def test_lookup_recovers_measured_points_and_refuses_incomplete_or_invalid_data(self):
        surface = CostSurface("historical", self.historical, self.budget)
        pairs = {key: (i + 1.0, i + 3.0) for i, (key, _) in enumerate(surface.points())}
        lookup = surface.bind(pairs)
        for key, shape in surface.points():
            self.assertEqual(lookup(shape.contexts, shape.shared_prompt_length), pairs[key])
        self.assertAlmostEqual(lookup((7, 8, 9, 10), 6)[1] - lookup((7, 8, 9, 10), 6)[0], 2)
        for contexts, prefix in (((), 6), ((6,) * 5, 6), ((6,), 1), ((11, 5), 6), ((12,), 6)):
            with self.subTest(contexts=contexts, prefix=prefix), self.assertRaises(ValueError):
                lookup(contexts, prefix)
        key = next(iter(pairs))
        with self.assertRaisesRegex(ValueError, "positive"):
            surface.bind(pairs | {key: (1, float("nan"))})
        pairs.pop(key)
        with self.assertRaisesRegex(ValueError, "all required"):
            surface.bind(pairs)

    def test_plan_marks_existing_receipts_and_supplemental_points_separately(self):
        panels = [
            (panel, [tuple(f"{i}:{j}" for j in range(4)) for i in range(len(rows))],
             {f"{i}:{j}": ((1,) * length, ()) for i, row in enumerate(rows) for j, length in enumerate(row)})
            for panel, rows in (("historical", self.historical), ("independent", self.independent))
        ]
        with patch("scripts.huginn_packloop_cost_surface.BATCH", 4), patch(
            "scripts.huginn_packloop_cost_surface.read_frozen_batches",
            return_value=({"tokens": self.budget + 1}, "checkpoint", "reference", panels),
        ):
            report = build_envelope_plan("assets", "reference")
        self.assertTrue(report["diagnostic_only"])
        historical, independent = (report["panels"][p] for p in ("historical", "independent"))
        self.assertLess(historical["reusable_points"], len(historical["points"]))
        self.assertEqual(independent["reusable_points"], len(independent["points"]))
        for data in (historical, independent):
            self.assertTrue(all(len(p["last_loop_paths_sha256"]) == 64 for p in data["points"]))

    def test_mixed_plan_measures_every_active_count_and_reuses_only_matching_holdout_anchors(self):
        cases = [tuple(f"gsm8k:{i * 4 + j}" for j in range(4)) for i in range(len(self.independent))]
        records = {key: ((0,) * n, None) for case, lengths in zip(cases, self.independent, strict=True)
                   for key, n in zip(case, lengths, strict=True)}
        inputs = (dict(tokens=self.budget + 1), "checkpoint", [("independent", cases, records)])
        seed_grid = panel_grid("independent", self.independent, batch=4, decode_positions=self.budget, width=8)
        key, shape = next(CostSurface("independent", self.independent, self.budget).points())
        paths = tuple(shape.paths(seed_grid["logical_slots"], 31, 8))
        anchor = dict(key=key, contexts=shape.contexts, shared_prompt_length=0, role="anchor",
                      last_loop_paths_sha256=digest(paths))
        holdout = {"panels": {"independent": {"points": [anchor]}}}
        with (patch("scripts.huginn_packloop_cost_surface.BATCH", 4),
              patch("scripts.huginn_packloop_cost_surface.read_single_pass_batches", return_value=inputs),
              patch("scripts.plan_huginn_packloop_holdout.build_holdout_plan", return_value=holdout)):
            report = build_envelope_plan("assets", cohort="cohort", mixed64_plan=("plan", "sha256"))
            anchor["last_loop_paths_sha256"] = "other geometry"
            with self.assertRaisesRegex(ValueError, "different four-bank arena"):
                build_envelope_plan("assets", cohort="cohort", mixed64_plan=("plan", "sha256"))
        self.assertEqual(report["mixed64_plan_sha256"], "sha256")
        self.assertEqual(report["timing_slots_sha256"], {"independent": digest(cases)})
        points = report["panels"]["independent"]["points"]
        self.assertEqual({point["active"] for point in points}, {1, 2, 3, 4})
        self.assertEqual([p["key"] for p in points if p["reusable_grid_index"] is not None], [key])
