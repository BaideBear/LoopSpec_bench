from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig
from bench.recurrent.forest_stage_budget import StageBudgetController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


class StageBudgetTests(TestCase):
    def test_profiles_only_change_execution_selection_within_each_context(self):
        from copy import deepcopy
        from scripts.run_huginn_stage_budget_controls import execution_profiles
        from scripts.run_huginn_attribution_controls import profiles_for
        from test_huginn_attribution_controls import cell
        original = cell(64, "independent")
        base = profiles_for(original)
        profiles = execution_profiles(original)
        self.assertEqual(len(profiles), 9)
        for cache in ("separate", "shared"):
            expected = deepcopy(base[f"{cache}_metadata_independent"])
            expected["alias"] = f"{cache}_full"
            self.assertEqual(expected, profiles[expected["alias"]])
            for suffix in ("local3", "global3", "remaining3"):
                variant = deepcopy(profiles[f"{cache}_{suffix}"])
                self.assertEqual(variant.pop("stage_budget")["rows_per_request"], 3)
                variant.update(alias=expected["alias"], implementation=expected["implementation"])
                self.assertEqual(variant, expected)

    def test_paused_states_resume_exactly_with_metadata_equivalent_physical_execution(self):
        requests = [Request("a", (1, 3, 1, 3), 19), Request("b", (4, 1, 2), 15),
                    Request("c", (6, 3), 11)]
        expected = Runtime(OracleExecutor(prediction), 3, 3).run(
            requests, lambda r: GreedyPipeline(r, 16))
        for rows, allocation, priority in product((2, 3), ("independent", "global"),
                                                   ("probability", "remaining")):
            results = []
            for quiet in (1, 8):
                cfg = ForestConfig(cells_per_request=4, prune_nodes=3,
                                   allocation="independent", fast_prepare=True,
                                   event_accounting=True)
                controller = StageBudgetController(16, (4, 8, 12), config=cfg,
                    loopfill=dict(indexed=True), stage_budget=dict(
                        rows_per_request=rows, allocation=allocation, priority=priority, min_active=1))
                executor = OracleExecutor(prediction)
                result = Runtime(executor, 3, 12, quiet_window=quiet).run(
                    requests, controller.make_policy, batch_policy=controller)
                self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                                 {k: r.tokens for k, r in expected.requests.items()})
                diagnostics = controller.diagnostics()
                self.assertEqual(sum(r.loop_rows for r in result.requests.values()),
                                 diagnostics["selected_cells"])
                self.assertTrue(diagnostics["stage_budget"]["counters"]["paused_row_steps"])
                self.assertTrue(diagnostics["stage_budget"]["counters"]["resumed_nodes"])
                self.assertFalse(executor.nodes or executor.prompts)
                for group in executor.batches:
                    self.assertLessEqual(len(group), rows * len({lane.key[0] for lane in group}))
                results.append((executor.batches, diagnostics["work"]))
            self.assertEqual(results[0], results[1], (rows, allocation, priority))

    def test_low_batch_falls_back_to_the_unchanged_residency_controller(self):
        from bench.recurrent.forest import ForestController
        request = Request("a", (2, 3), 12)
        cfg = ForestConfig(cells_per_request=4, prune_nodes=3,
                           allocation="independent", fast_prepare=True, event_accounting=True)
        traces = []
        for cls in (ForestController, StageBudgetController):
            kwargs = dict(config=cfg)
            if cls is StageBudgetController:
                kwargs["stage_budget"] = {}
            c = cls(16, (4, 8, 12), **kwargs)
            executor = OracleExecutor(prediction)
            result = Runtime(executor, 1, 4, quiet_window=8).run(
                [request], c.make_policy, batch_policy=c)
            traces.append((result.requests["a"].tokens, executor.batches, c.diagnostics()["work"]))
        self.assertEqual(traces[0], traces[1])

    def test_huginn_physical_boundary_preserves_quiet_execution_with_paused_nodes(self):
        import torch
        from scripts.run_huginn_attribution_controls import profiles_for
        from test_huginn_attribution_controls import cell
        from test_recurrent_quiet import work
        from test_recurrent_quiet_execution import PhysicalBridge
        import test_recurrent_sglang_huginn as huginn_tests
        from bench.recurrent.benchmark import run_arm

        requests = [Request(str(i), (2, 3, 1, 2 + i), 9) for i in range(3)]
        for cache in ("separate", "shared"):
            for allocation, priority in (("independent", "probability"), ("global", "remaining"),
                                         ("independent", "protected"), ("global", "protected")):
                results = []
                implementations = [("reference", "plain"), ("reference", "metadata")]
                if priority == "protected":
                    implementations.extend([("direct", "plain"), ("direct", "metadata")])
                for backend, mode in implementations:
                    spec = profiles_for(cell(8))[f"{cache}_{mode}_independent"]
                    bridge = PhysicalBridge(self, capacity=4096)
                    bridge.native.mapping = torch.full((256, 128), -1, dtype=torch.int32)
                    bridge.native.row_ids = torch.arange(256, dtype=torch.int64)
                    executor = huginn_tests.HuginnTimelineTests.executor(
                        32, 4096, (8, 16, 24, 32), bridge)
                    executor.use_quiet_execution(spec["bulk_execution"])
                    runtime = Runtime(executor, 3, 51, quiet_window=spec["quiet_window"])
                    result, diagnostics = run_arm(runtime, requests, "forest_stage_budget", 8,
                        target_depth=32, forest=spec["config"], loopfill=spec["loopfill"],
                        stage_budget=dict(rows_per_request=3, allocation=allocation,
                                          priority=priority, min_active=1,
                                          selection_backend=backend))
                    results.append((work(result), bridge.core_trace, bridge.coda_decode,
                                    diagnostics["forest"]["work"]))
                    self.assertGreater(diagnostics["forest"]["stage_budget"]["counters"]["paused_row_steps"], 0)
                    self.assertFalse(executor.sequences or executor.request_coda_groups)
                    self.assertEqual(sorted(executor.free), list(range(4096)))
                for result in results[1:]:
                    self.assertEqual(results[0], result)
