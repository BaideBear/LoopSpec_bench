from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Retention, Runtime
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


class BoundedOracle(OracleExecutor):
    def __init__(self, bound):
        super().__init__(prediction)
        self.verified = set()
        self.bound = bound
        self.peak = 0

    def retain(self, retention):
        self.verified.update(retention.verified)
        super().retain(retention)

    def advance(self, batch):
        result = super().advance(batch)
        # Committed prefixes have their own capacity. The bounded speculation
        # arena must release pruned nodes BEFORE allocating this frontier.
        live = len(self.nodes.keys() - self.verified)
        assert live <= self.bound, (live, self.bound)
        self.peak = max(self.peak, live)
        return result


class ConfidencePruningTests(TestCase):
    def test_global_budget_moves_between_requests_after_confidence_feedback(self):
        c = ForestController(4, (1, 2), config=ForestConfig(3, prune_nodes=2),
                             loopfill=dict(suffix_budget=0))
        a, b = [c.make_policy(Request(key, (2,), 20)) for key in ("a", "b")]
        for p in (a, b):
            p.start(1)
            first = p._new(3, p.nodes[p.root], .9 if p is a else .01)
            second = p._new(4, p.nodes[p.root], .8 if p is a else .005)
            p._new(5, first, .99)
            p._new(6, second, .99)
        removed = c.prepare((a, b))
        self.assertEqual((len(a.nodes), len(b.nodes)), (5, 1))
        self.assertTrue(removed.discarded)
        self.assertTrue(a.root in a.nodes and b.root in b.nodes)
        for node in a.nodes.values():
            if node.key != a.root:
                node.weight = .001
        first = b._new(3, b.nodes[b.root], .99)
        second = b._new(4, b.nodes[b.root], .98)
        b._new(5, first, .99)
        b._new(6, second, .99)
        c.prepare((a, b))
        self.assertEqual((len(a.nodes), len(b.nodes)), (1, 5))
        self.assertEqual(c.max_request_candidates, 4)

    def test_equal_scores_keep_ancestor_closure_and_all_exact_roots(self):
        c = ForestController(4, (1, 2), config=ForestConfig(2, prune_nodes=1), loopfill=dict(suffix_budget=0))
        policies = [c.make_policy(Request(key, (2,), 12)) for key in ("a", "b", "c")]
        for p in policies:
            p.start(1)
            child = p._new(2, p.nodes[p.root], 1.0)
            p._new(3, child, 1.0)
        c.prepare(policies)
        self.assertEqual([len(p.nodes) for p in policies], [2, 2, 2])
        for p in policies:
            self.assertTrue(all(n.key == p.root or n.parent in p.nodes for n in p.nodes.values()))

    def test_threshold_drops_low_confidence_without_padding_budget(self):
        c = ForestController(4, (1, 2), config=ForestConfig(9, prune_nodes=8, min_confidence=.2),
                             loopfill=dict(suffix_budget=0))
        p = c.make_policy(Request("a", (2,), 12))
        p.start(1)
        child = p._new(2, p.nodes[p.root], .4)
        p._new(3, child, .4)  # Path confidence .16, despite edge confidence .4.
        p._new(4, p.nodes[p.root], .1)
        c.prepare((p,))
        self.assertEqual(set(p.nodes), {p.root, child.key})

    def test_pruning_reclaims_kv_before_advance_and_preserves_ar_under_eos_and_arrivals(self):
        requests = [Request("a", (1, 3, 1, 3), 21), Request("b", (3, 4), 17, eos_ids=frozenset((9,))),
                    Request("c", (5, 2, 1), 19)]
        for n, allocation, threshold, continuous in product((0, 1, 3, 4, 8), ("independent", "global"),
                                                           (0.0, .25), (False, True)):
            with self.subTest(n=n, allocation=allocation, threshold=threshold, continuous=continuous):
                reqs = [replace(r, arrival_tick=i*3 if continuous else 0) for i, r in enumerate(requests)]
                executor = BoundedOracle(3*(n+1))
                c = ForestController(4, (1, 2), config=ForestConfig(n+1, allocation=allocation,
                                                                  prune_nodes=n, min_confidence=threshold),
                                     loopfill=dict(indexed=True))
                result = Runtime(executor, 3, 3*(n+1)).run(reqs, c.make_policy, batch_policy=c, continuous=continuous)
                expected = Runtime(OracleExecutor(prediction), 3, 3).run(requests, lambda r: GreedyPipeline(r, 4))
                self.assertEqual({k: r.tokens for k, r in result.requests.items()},
                                 {k: r.tokens for k, r in expected.requests.items()})
                stats = c.diagnostics()
                self.assertEqual(stats["selected_cells"], sum(r.loop_rows for r in result.requests.values()))
                self.assertEqual(stats["paused_node_steps"], 0)
                self.assertFalse(executor.nodes or executor.prompts)
                for work in stats["work"].values():
                    self.assertEqual(work["outstanding"], 0)
                    self.assertEqual(work["executed"], work["committed"]+work["discarded"])

    def test_invalid_confidence_budget_cannot_silently_change_the_execution_scope(self):
        for options in (dict(prune_nodes=8), dict(prune_nodes=-1), dict(min_confidence=.1),
                        dict(min_confidence=float("nan")), dict(prune_nodes=1, priority="remaining")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ForestConfig(**options)

    def test_runtime_rejects_early_commit_foreign_discard_or_exact_root_eviction(self):
        for prepare in (
            lambda policies: Retention(verified=(policies[0].root,)),
            lambda policies: Retention(discarded=(("other", 0),)),
            lambda policies: Retention(discarded=(policies[0].root,)),
        ):
            c = ForestController(4, (1, 2))
            c.prepare = prepare
            executor = OracleExecutor(prediction)
            with self.assertRaisesRegex(ValueError, "only discard speculative"):
                Runtime(executor, 1, 17).run([Request("a", (2,), 8)], c.make_policy, batch_policy=c)
            self.assertFalse(executor.batches or executor.nodes)
