from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench.common import ROOT, digest, write_json
from bench.recurrent import paired64
from scripts import plan_huginn_ragged_calibration as planner
from scripts.plan_huginn_ragged_calibration import bounds, progress_shapes, ragged_plan, tail_progress_shapes


class RaggedCalibrationTests(TestCase):
    prompts = [(10, 11, 12), (30,), (10, 11, 12), (12, 11, 10)]

    def test_single_pass_uses_only_frozen_inputs_and_timing_slot_order(self):
        with TemporaryDirectory(dir=ROOT) as directory:
            assets = Path(directory)
            model, batch = "huginn-3.5b", 64
            datasets = ("gsm8k", "math500", "humaneval")
            checkpoint = assets / "models" / "Huginn-3.5B"
            write_json(checkpoint / "benchmark_manifest.json", dict(weights_verified=True, manifest_sha256="weights"))
            write_json(checkpoint / "config.json",
                       dict(num_key_value_heads=55, head_dim=96, n_layers_in_recurrent_block=4))

            def input_file(name, n):
                pairs = ((dataset, i) for dataset in datasets for i in range(n))
                rows = [dict(id=f"{dataset}:{i}", dataset=dataset, index=i,
                             input_ids_by_model={model: [i + 1]}, input_sha256_by_model={model: digest([i + 1])})
                        for dataset, i in pairs]
                path = assets / name
                write_json(path, dict(records=rows))
                return path, paired64.sha256_file(path)

            historical, canonical_sha = input_file("historical.json", 5)
            expanded, expanded_sha = input_file("expanded.json", 128)
            config = dict(datasets=datasets, independent_samples_per_dataset=128,
                          canonical=dict(path=historical.name, sha256=canonical_sha),
                          independent_cohort_sha256=expanded_sha, tokens=128)
            with (patch.object(planner, "CONFIG", assets / "matrix.json"),
                  patch.object(planner, "load_reference", side_effect=AssertionError("unexpected HF outputs"))):
                write_json(planner.CONFIG, config)
                _, observed_checkpoint, panels = planner.read_single_pass_batches(assets, expanded, batch)
                self.assertEqual(observed_checkpoint, "weights")
                for (name, cohort, count), (panel, slots, records) in zip(
                    (("historical", None, 15), ("independent", expanded, 6)), panels, strict=True,
                ):
                    self.assertEqual((panel, len(slots)), (name, count))
                    expected, cases = paired64.load_cases(config, assets, cohort, model, name, batch)
                    self.assertEqual((slots, records), (paired64.execution_slots(cases, datasets), expected))
                    self.assertTrue(all(len(case) == batch for case in slots))
                    self.assertTrue(all(target is None for _, target in records.values()))
                write_json(expanded, dict(records=[]))
                with self.assertRaisesRegex(ValueError, "Frozen input file digest differs"):
                    planner.read_single_pass_batches(assets, expanded, batch)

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

    def test_progress_changes_only_visible_private_tails(self):
        prompts = [(1, 2), (1, 2), (5, 6, 7)]
        plan = ragged_plan(prompts, 127, 8, share_identical_prompts=True)
        view = plan.at_progress((0, 30, 127))
        self.assertEqual(view.contexts, (2, 32, 130))
        self.assertEqual(view.capacity, plan.capacity)
        for loop in (0, 31):
            for row, progress in enumerate((0, 30, 127)):
                prefix, writes = view.paths(row, loop, 8)
                end_prefix, end_writes = plan.paths(row, loop, 8)
                path = end_prefix + end_writes
                start = len(prompts[row]) + progress
                self.assertEqual(prefix, path[:start])
                self.assertEqual(writes, path[start:start + 8])
            self.assertEqual(view.paths(0, loop, 8)[0], view.paths(1, loop, 8)[0][:2])
        for invalid in ((0, 127), (0, 128, 127), (0, -1, 127), (True, 0, 127)):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "reserved decode budget"):
                plan.at_progress(invalid)

    def test_skewed_batch_reaches_real_longest_context_without_aliasing_independent_inputs(self):
        prompts = [(1, 2, 3, 4), (1, 2, 3, 4), (5,)]
        shared, independent = (list(progress_shapes(prompts, 127, 8, share_identical_prompts=share))
                               for share in (True, False))
        self.assertEqual([s["shape"] for s in independent], ["start", "midpoint", "skewed", "last"])
        for a, b in zip(shared, independent, strict=True):
            self.assertEqual(a["contexts"], b["contexts"])
            self.assertEqual(a["candidate_slots"], b["candidate_slots"])
            self.assertEqual(b["visible_history_slots"] - a["visible_history_slots"], 4)
            self.assertNotEqual(a["route_sha256"], b["route_sha256"])
        self.assertEqual(independent[2]["generated_by_row"], [127, 63, 0])
        self.assertEqual(independent[2]["contexts"], [131, 67, 1])

    def test_tail_preserves_survivor_addresses_and_occupancy(self):
        base = ragged_plan(self.prompts, 127, 8, share_identical_prompts=True)
        reordered = base.at_progress((7, 8, 9, 10)).select_rows((1, 3))
        self.assertEqual(reordered.contexts, (9, 13))
        for view, shape in tail_progress_shapes(base, 8, 3):
            self.assertEqual((shape["active_requests"], shape["active_rows"]), (3, [0, 1, 3]))
            self.assertEqual(view.capacity, base.capacity)
            self.assertEqual(tuple(shape["contexts"]), view.contexts)
            full_progress = [127] * len(self.prompts)
            for row, progress in zip(shape["active_rows"], shape["generated_by_row"], strict=True):
                full_progress[row] = progress
            full = base.at_progress(full_progress)
            for idx, row in enumerate(shape["active_rows"]):
                for loop in (0, 31):
                    self.assertEqual(view.paths(idx, loop, 8), full.paths(row, loop, 8))
            self.assertEqual(shape["candidate_slots"], 24)
        for indices in ((), (-1,), (1, 1), (3, 1), (True,)):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "frozen order"):
                base.select_rows(indices)
        for n in (0, True, 4, 5):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "Tail active"):
                list(tail_progress_shapes(base, 8, n))
