from copy import deepcopy
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.forest_opportunity import (
    OpportunityController, dependency_bundle, matched_choices, summarize,
)
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_runtime import OracleExecutor
from test_recurrent_forest import prediction


def row(i, completed, parent=None, *, root=False, score=1., request="x"):
    return dict(key=[request, i], parent=None if parent is None else [request, parent],
                root=root, completed=completed, depth=8, position=i, score=score,
                target_ready=False)


class OpportunityTests(TestCase):
    def test_dependency_closure_includes_equal_stage_ancestors(self):
        rows = [row(0, 2, root=True), row(1, 2, 0), row(2, 2, 1)]
        states = {tuple(r["key"]): r for r in rows}
        self.assertEqual(dependency_bundle(("x", 2), states, set(states)), set(states))
        states["x", 1]["completed"] = 1
        self.assertIsNone(dependency_bundle(("x", 2), states, set(states)))

    def test_advanced_or_committed_parent_needs_no_duplicate_work(self):
        rows = [row(0, 3, root=True), row(1, 2, 0), row(2, 2, 99)]
        states = {tuple(r["key"]): r for r in rows}
        self.assertEqual(dependency_bundle(("x", 1), states, set(states)), {("x", 1)})
        self.assertEqual(dependency_bundle(("x", 2), states, set(states)), {("x", 2)})

    def test_choice_uses_only_current_inputs_and_respects_budget_and_roots(self):
        rows = [row(0, 6, root=True), row(1, 1, 0, score=.9),
                row(0, 6, root=True, request="y"), row(1, 5, 0, score=.6, request="y"),
                row(2, 1, 0, score=.8, request="y")]
        before = deepcopy(rows)
        ready = [r["key"] for r in rows]
        c = matched_choices(rows, ready)
        p = matched_choices(rows, ready, remaining=True)
        self.assertNotEqual(c, p)
        self.assertEqual(len(c), 4)
        self.assertEqual(len(p), 4)
        self.assertTrue({("x", 0), ("y", 0)} <= c & p)
        self.assertEqual(rows, before)

    def test_observation_preserves_output_execution_and_controller_work(self):
        requests = [Request("a", (1, 2, 3), 9), Request("b", (3, 1), 9)]
        results, events = [], []
        cfg = ForestConfig(cells_per_request=4, prune_nodes=3, allocation="independent",
                           fast_prepare=True, event_accounting=True)
        for traced in (False, True):
            executor = OracleExecutor(prediction)
            kwargs = dict(config=cfg, loopfill=dict(topk=2, suffix_budget=0))
            controller = (OpportunityController(8, (2, 4), sink=events.append, **kwargs)
                          if traced else ForestController(8, (2, 4), **kwargs))
            result = Runtime(executor, 2, 8).run(requests, controller.make_policy,
                                                batch_policy=controller)
            results.append(([(rid, r.tokens, r.loop_steps, r.loop_rows)
                             for rid, r in result.requests.items()],
                            result.forwards, executor.batches, controller.diagnostics()["work"]))
        self.assertEqual(results[0], results[1])
        report = summarize(events)
        self.assertEqual(report["counts"]["commit_events"], 16)
        self.assertEqual(report["counts"]["executed_rows"], sum(
            len(e["lanes"]) for e in events if e["kind"] == "advance"))
        self.assertFalse(report["future_labels_used_by_scheduler"])
        self.assertTrue(report["counts"]["partial_rows"])

    def test_observation_preserves_execution_with_actual_pauses(self):
        requests = [Request("a", (1, 3, 1, 3), 12), Request("b", (4, 1, 2), 10)]
        events, runs = [], []
        cfg = ForestConfig(cells_per_request=2)
        for traced in (False, True):
            executor = OracleExecutor(prediction)
            controller = (OpportunityController(8, (2, 4), config=cfg, sink=events.append)
                          if traced else ForestController(8, (2, 4), config=cfg))
            result = Runtime(executor, 2, 32).run(requests, controller.make_policy,
                                                 batch_policy=controller)
            runs.append(([(rid, r.tokens, r.loop_rows) for rid, r in result.requests.items()],
                         executor.batches, controller.diagnostics()["work"]))
            self.assertTrue(controller.paused_node_steps)
        self.assertEqual(runs[0], runs[1])
        self.assertGreater(summarize(events)["counts"]["partial_rows"], 0)
