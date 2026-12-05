from unittest import TestCase

from bench.recurrent.forest import ForestConfig
from bench.recurrent.forest_stage_budget import StageBudgetController, protected_choices
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


class ProtectedPathTests(TestCase):
    def test_profiles_change_only_execution_control_and_keep_strong_local(self):
        from copy import deepcopy
        from scripts.run_huginn_stage_budget_controls import execution_profiles
        from test_huginn_attribution_controls import cell
        profiles = execution_profiles(cell(64, "independent"), protect_paths=True)
        self.assertEqual(list(profiles), ["ar", "shared_full",
                                         "shared_path_local3", "shared_path_global3"])
        for name, allocation in (("shared_path_local3", "independent"),
                                 ("shared_path_global3", "global")):
            variant = deepcopy(profiles[name])
            budget = variant.pop("stage_budget")
            self.assertEqual(budget["priority"], "protected")
            self.assertEqual(budget["allocation"], allocation)
            variant.update(alias="shared_full", implementation="forest")
            self.assertEqual(variant, profiles["shared_full"])

    def test_long_visible_path_is_not_cut_to_meet_soft_budget(self):
        rows = [
            dict(key=["a", i], parent=["a", i - 1] if i else None,
                 root=i == 0, completed=16 - i * 2, depth=32, position=i, score=.9 ** i)
            for i in range(5)]
        rows.append(dict(key=["a", 5], parent=["a", 0], root=False,
                         completed=0, depth=32, position=1, score=.1))
        runnable = {tuple(r["key"]) for r in rows}
        selected, protected = protected_choices(rows, runnable)
        self.assertEqual(selected, {("a", i) for i in range(5)})
        self.assertEqual(selected, protected)
        self.assertNotIn(("a", 5), selected)

    def test_equal_stage_child_requires_ancestor_and_runnable_root(self):
        rows = [dict(key=["a", i], parent=["a", i - 1] if i else None,
                     root=i == 0, completed=8, depth=32, position=i, score=.9 ** i)
                for i in range(4)]
        chosen, _ = protected_choices(rows, {("a", i) for i in range(4)})
        self.assertEqual(chosen, {("a", i) for i in range(4)})
        with self.assertRaises(ValueError):
            protected_choices(rows, {("a", 1)})

    def test_local_and_global_pause_resume_preserve_exact_outputs_and_quiet_work(self):
        requests = [Request(str(i), (2, 3, i + 1), 24) for i in range(3)]
        expected = Runtime(OracleExecutor(prediction), 3, 12).run(
            requests, lambda r: GreedyPipeline(r, 16))
        for allocation in ("independent", "global"):
            traces = []
            for quiet in (1, 8):
                cfg = ForestConfig(cells_per_request=6, prune_nodes=5,
                    allocation="independent", fast_prepare=True, event_accounting=True)
                controller = StageBudgetController(16, (4, 8, 12), config=cfg,
                    loopfill=dict(indexed=True),
                    stage_budget=dict(priority="protected", allocation=allocation, min_active=1))
                executor = OracleExecutor(prediction)
                result = Runtime(executor, 3, 18, quiet_window=quiet).run(
                    requests, controller.make_policy, batch_policy=controller)
                self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                                 {k: r.tokens for k, r in expected.requests.items()})
                diagnostics = controller.diagnostics()
                self.assertGreater(diagnostics["stage_budget"]["counters"]["protected_rows_at_decisions"], 0)
                self.assertEqual(sum(r.loop_rows for r in result.requests.values()),
                                 diagnostics["selected_cells"])
                for work in diagnostics["work"].values():
                    self.assertFalse(work["outstanding"])
                    self.assertEqual(work["executed"], work["committed"] + work["discarded"])
                self.assertFalse(executor.nodes or executor.prompts)
                traces.append((executor.batches, diagnostics["work"]))
            self.assertEqual(traces[0], traces[1])
