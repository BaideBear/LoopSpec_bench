from unittest import TestCase

from bench.recurrent.forest import ForestConfig
from bench.recurrent.forest_stage_budget import (
    StageBudgetController, protected_choices, protected_node_choices,
)
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


class ProtectedPathTests(TestCase):
    def test_direct_profiles_keep_reference_and_physical_configuration(self):
        from copy import deepcopy
        from scripts.run_huginn_stage_budget_controls import execution_profiles
        from test_huginn_attribution_controls import cell
        profiles = execution_profiles(cell(64, "independent"), protect_paths=True, direct=True)
        self.assertEqual(len(profiles), 5)
        for name in ("shared_path_local_reference", "shared_path_local_direct",
                     "shared_path_global_direct"):
            spec = deepcopy(profiles[name])
            cfg = spec.pop("stage_budget")
            self.assertEqual(cfg["selection_backend"], "reference" if "reference" in name else "direct")
            spec.update(alias="shared_full", implementation="forest")
            self.assertEqual(spec, profiles["shared_full"])

    def test_only_explicit_direct_study_can_extend_the_batch_qualification(self):
        from scripts.run_huginn_stage_budget_controls import execution_profiles
        from scripts.run_huginn_attribution_controls import profiles_for
        from test_huginn_attribution_controls import cell
        for batch in (16, 32):
            with self.assertRaises(ValueError):
                profiles_for(cell(batch, "independent"))
            with self.assertRaises(ValueError):
                execution_profiles(cell(batch, "independent"), protect_paths=True)
            profiles = execution_profiles(
                cell(batch, "independent"), protect_paths=True, direct=True)
            self.assertEqual(len(profiles), 5)
            self.assertEqual(profiles["shared_path_local_direct"]["stage_budget"]["min_active"], 16)

    def test_direct_selector_matches_reference_on_irregular_partial_trees(self):
        import random
        from bench.recurrent.policies import _Node
        from bench.recurrent.forest_opportunity import snapshot
        rng = random.Random(20261205)
        for _ in range(200):
            policies, nodes, groups = [], {}, []
            for request in range(rng.randint(1, 8)):
                name = str(request)
                root = _Node((name, 0), None, 9, 7, completed=rng.randrange(32))
                live = {root.key: root}
                for i in range(1, rng.randrange(2, 15)):
                    parent = rng.choice(list(live.values()))
                    node = _Node((name, i), parent.key, parent.position + 1, i,
                        completed=rng.randrange(32),
                        weight=rng.choice((0., .1, .5, 1., 1e-100, rng.random())))
                    live[node.key] = node
                    parent.children[i] = node.key
                policy = GreedyPipeline(Request(name, (1,), 32), 32)
                policy.nodes, policy.root = live, root.key
                policies.append(policy)
                nodes.update(live)
                groups.append({k for k in live if k == root.key or rng.random() < .8})
            rows = snapshot(policies)
            runnable = set().union(*groups)
            for cap in (1, 3, 7):
                expected_global = protected_choices(rows, runnable, cap)
                self.assertEqual(
                    protected_node_choices(nodes, [p.root for p in policies], runnable, cap),
                    expected_global)
                local_chosen, local_protected = set(), set()
                for policy, group in zip(policies, groups):
                    chosen, protected = protected_choices(
                        snapshot([policy]), group, cap)
                    local_chosen.update(chosen)
                    local_protected.update(protected)
                self.assertEqual(
                    protected_node_choices(nodes, [p.root for p in policies], runnable,
                                           cap, allocation="independent"),
                    (local_chosen, local_protected))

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
            for backend, quiet in (("reference", 1), ("reference", 8),
                                   ("direct", 1), ("direct", 8)):
                cfg = ForestConfig(cells_per_request=6, prune_nodes=5,
                    allocation="independent", fast_prepare=True, event_accounting=True)
                controller = StageBudgetController(16, (4, 8, 12), config=cfg,
                    loopfill=dict(indexed=True),
                    stage_budget=dict(priority="protected", allocation=allocation, min_active=1,
                                      selection_backend=backend))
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
            for trace in traces[1:]:
                self.assertEqual(traces[0], trace)
