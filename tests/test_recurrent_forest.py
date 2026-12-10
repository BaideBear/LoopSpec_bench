from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Readout, Request, Runtime
from test_recurrent_runtime import OracleExecutor


def prediction(prefix, kind):
    token = (sum(prefix) + len(prefix)) % 67
    wrong = (token + 1) % 67
    # Some prefixes have a good shallow candidate; others a confident error.
    top = ((token, .7), (wrong, .2)) if sum(prefix) % 3 else ((wrong, .8), (token, .1))
    return Readout(token if kind == "target" else top[0][0], top if kind == "draft" else ())


class ForestTests(TestCase):
    def test_exactness_dependencies_and_cell_conservation_under_pauses(self):
        requests = [Request("a", (1, 3, 1, 3), 17), Request("b", (4, 1, 2), 13),
                    Request("c", (6, 3), 11, eos_ids=frozenset((4,)))]
        for depth, cells, allocation, priority in product((4, 8), (1, 2, 4, 9),
                                                         ("global", "independent"),
                                                         ("probability", "remaining")):
            with self.subTest(depth=depth, cells=cells, allocation=allocation, priority=priority):
                expected = Runtime(OracleExecutor(prediction), 3, 3).run(
                    requests, lambda r: GreedyPipeline(r, depth))
                executor = OracleExecutor(prediction)
                control = ForestController(depth, (1, 2), config=ForestConfig(cells, allocation, priority),
                                           loopfill=dict(indexed=True))
                result = Runtime(executor, 3, 27).run(requests, control.make_policy, batch_policy=control)
                self.assertEqual({k: v.tokens for k, v in result.requests.items()},
                                 {k: v.tokens for k, v in expected.requests.items()})
                self.assertFalse(executor.prompts or executor.nodes)
                report = control.diagnostics()
                self.assertEqual(sum(v.loop_rows for v in result.requests.values()), report["selected_cells"])
                for key, work in report["work"].items():
                    self.assertEqual(work["outstanding"], 0)
                    self.assertEqual(work["executed"], result.requests[key].loop_rows)
                    self.assertEqual(work["committed"], depth * (len(result.requests[key].tokens) - 1))
                    self.assertEqual(work["executed"], work["committed"] + work["discarded"])
                for batch in executor.batches:
                    self.assertLessEqual(len(batch), len({l.key[0] for l in batch}) * cells)
                if cells == 1:
                    self.assertEqual(sum(v.loop_rows for v in result.requests.values()),
                                     sum(v.loop_rows for v in expected.requests.values()))

    def test_global_allocation_is_heterogeneous_and_preserves_exact_root_floor(self):
        control = ForestController(4, (1, 2), config=ForestConfig(2))
        policies = [control.make_policy(Request(key, (2,), 10)) for key in ("a", "b")]
        for p in policies:
            p.start(1)
            p.nodes[p.root].completed = 1
        a, b = policies
        a._new(2, a.nodes[a.root], .9)
        a._new(3, a.nodes[a.root], .8)
        b._new(4, b.nodes[b.root], .1)
        groups = control.plan(tuple(policies))
        self.assertEqual(tuple(map(len, groups)), (3, 1))
        self.assertTrue(all(p.root in {l.key for l in g} for p, g in zip(policies, groups)))
        control.config = replace(control.config, allocation="independent")
        self.assertEqual(tuple(map(len, control.plan(tuple(policies)))), (2, 2))

    def test_child_at_same_depth_requires_selected_ancestor(self):
        control = ForestController(4, (1, 2), config=ForestConfig(3, priority="remaining"))
        p = control.make_policy(Request("a", (2,), 10))
        p.start(1)
        root = p.nodes[p.root]
        child = p._new(2, root, .6)
        grandchild = p._new(3, child, 1)
        root.completed = child.completed = grandchild.completed = 1
        group, = control.plan((p,))
        self.assertEqual([l.key for l in group], [root.key, child.key, grandchild.key])
        control.config = replace(control.config, cells_per_request=2)
        group, = control.plan((p,))
        self.assertEqual([l.key for l in group], [root.key, child.key])

    def test_continuous_admission_keeps_request_identity_and_root_progress(self):
        requests = [Request(str(i), (i + 1, 3), 8, arrival_tick=i * 3) for i in range(8)]
        control = ForestController(4, (1, 2), config=ForestConfig(2))
        executor = OracleExecutor(prediction)
        result = Runtime(executor, 3, 6).run(requests, control.make_policy, batch_policy=control, continuous=True)
        for request in requests:
            expected = Runtime(OracleExecutor(prediction), 1, 1).run([replace(request, arrival_tick=0)],
                                                                   lambda r: GreedyPipeline(r, 4))
            self.assertEqual(result.requests[request.request_id].tokens,
                             expected.requests[request.request_id].tokens)
        control.diagnostics()
        self.assertFalse(executor.nodes)

    def test_invalid_budget_fails_instead_of_starving_exact_paths(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                ForestConfig(value)

    def test_shared_measurement_exports_actual_work_and_exact_outputs(self):
        from bench.recurrent.benchmark import measure_fixed_arm

        requests = [Request("a", (1, 3), 8), Request("b", (3, 5), 8)]
        runtime = Runtime(OracleExecutor(prediction), 2, 8)
        common = dict(require_full_batch=True, formal=True, shared_ar_only=True)
        ar, expected = measure_fixed_arm(runtime, requests, None, "ar", 1, lambda: None,
                                        lambda: 0, lambda: None, **common)
        actual, output = measure_fixed_arm(runtime, requests, None, "forest", 1, lambda: None,
                                          lambda: 0, lambda: None, forest=dict(cells_per_request=2), **common)
        self.assertEqual(output, expected)
        self.assertEqual(actual["loop_rows"], actual["forest"]["selected_cells"])
        self.assertEqual(actual["max_forward_requests"], 2)
        self.assertNotIn("forest", ar)

    def test_layout_controls_preserve_loopfill_frontiers_before_physical_packing(self):
        requests = [Request("a", (1, 3, 1, 3), 20), Request("b", (4, 1, 2), 16)]
        for nodes in (8, 16):
            reference = OracleExecutor(prediction)
            Runtime(reference, 2, 34).run(requests, lambda r: LoopFill(r, 4, (1, 2), nodes=nodes, indexed=True))
            for layout in ("split", "tree"):
                executor = OracleExecutor(prediction)
                control = ForestController(4, (1, 2), config=ForestConfig(nodes+1, layout=layout),
                                           loopfill=dict(nodes=nodes, indexed=True))
                Runtime(executor, 2, 34).run(requests, control.make_policy, batch_policy=control)
                normalized = [tuple(replace(lane, tree_pack=False) for lane in batch) for batch in executor.batches]
                self.assertEqual(normalized, reference.batches)
