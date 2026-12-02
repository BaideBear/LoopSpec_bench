from math import fsum
from unittest import TestCase
from unittest.mock import patch

from bench.common import digest
from bench.recurrent.matrix import HUGINN_DEPTH
from scripts.huginn_packloop_cost_surface import CostSurface
from scripts.plan_huginn_packloop_grid import WIDTH, panel_grid
from scripts.plan_huginn_packloop_holdout import build_holdout_plan, frozen_shape, holdout_points
from scripts.plan_huginn_ragged_calibration import ragged_plan


class HuginnPackLoopHoldoutTests(TestCase):
    def test_mixed_plan_qualifies_only_the_timed_inputs_without_a_reference(self):
        cases = [tuple(f"gsm8k:{i}" for i in range(64))]
        records = {rid: ((0,) * (i + 1), None) for i, rid in enumerate(cases[0])}
        config = dict(tokens=128, datasets=["gsm8k"], canonical=dict(sha256="historical"),
                      independent_cohort_sha256="cohort")
        results = config, "checkpoint", [("independent", cases, records)]
        binding = ("frozen-64", "plan-digest")
        with patch("scripts.plan_huginn_packloop_holdout.read_single_pass_batches", return_value=results) as load:
            report = build_holdout_plan("assets", cohort="cohort-path", mixed64_plan=binding)
        load.assert_called_once_with("assets", "cohort-path", 64, mixed64_plan=binding)
        self.assertEqual(report["mixed64_plan_sha256"], "plan-digest")
        self.assertEqual(report["timing_slots_sha256"], {"independent": digest(cases)})
        self.assertNotIn("independent_reference_sha256", report)
        holdouts = [p for p in report["panels"]["independent"]["points"] if p["role"] == "holdout"]
        self.assertEqual({p["case_sha256"] for p in holdouts}, {digest(cases[0])})

    def test_controls_use_only_distinct_measured_anchors_and_original_row_order(self):
        prompts = [(9, 3, 16, 8), (7, 3, 25, 11), (8, 4, 27, 20)]
        cases = [tuple(f"gsm8k:{i * 4 + j}" for j in range(4)) for i in range(3)]
        budget = 15
        capacity = panel_grid("independent", prompts, batch=4, decode_positions=budget, width=WIDTH)["logical_slots"]
        domain = CostSurface("independent", prompts, budget)
        result = holdout_points(domain, prompts, cases, budget, capacity, (2, 4))
        anchors = {p["key"] for p in result if p["role"] == "anchor"}
        heldout = [p for p in result if p["role"] == "holdout"]
        self.assertEqual({p["active"] for p in heldout}, {2, 4})
        self.assertEqual({p["phase"] for p in heldout}, {"quarter", "skewed"})
        self.assertEqual(anchors, {w["key"] for p in heldout for w in p["weights"]})
        self.assertEqual(len(heldout), len({p["last_loop_paths_sha256"] for p in heldout}))
        for point in heldout:
            self.assertGreater(len(point["weights"]), 1)
            self.assertAlmostEqual(fsum(w["weight"] for w in point["weights"]), 1)
            self.assertEqual(tuple(sorted(point["active_rows"])), point["active_rows"])
            shape = frozen_shape(point)
            self.assertEqual(shape.contexts, tuple(point["prompt_lengths"][r] + g for r, g in
                                                  zip(point["active_rows"], point["generated_by_row"], strict=True)))
            self.assertEqual(digest(tuple(shape.paths(capacity, HUGINN_DEPTH - 1, WIDTH))),
                             point["last_loop_paths_sha256"])

    def test_tail_leaves_completed_leases_in_place(self):
        lengths, budget = (13, 3, 8, 9), 15
        full = ragged_plan([range(n) for n in lengths], budget, WIDTH, share_identical_prompts=False)
        point = dict(prompt_lengths=lengths, budget=budget, shared_prompt_length=0,
                     active_rows=(0, 2), generated_by_row=(1, 4))
        tail = frozen_shape(point)
        later = full.at_progress((1, 0, 4, 0))
        self.assertEqual(list(tail.paths(full.capacity, 2, 3)), [later.paths(i, 2, 3) for i in (0, 2)])
        with self.assertRaisesRegex(ValueError, "more KV slots"):
            list(tail.paths(full.capacity - 1, 2, 3))

    def test_historical_keeps_only_the_prompt_shared(self):
        point = dict(prompt_lengths=[9] * 4, budget=15, shared_prompt_length=9,
                     active_rows=(0, 3), generated_by_row=(3, 9))
        shape = frozen_shape(point)
        a, b = shape.paths(shape.view.capacity, 0, 8)
        self.assertEqual(a[0][:9], b[0][:9])
        self.assertFalse(set(a[0][9:] + a[1]) & set(b[0][9:] + b[1]))
