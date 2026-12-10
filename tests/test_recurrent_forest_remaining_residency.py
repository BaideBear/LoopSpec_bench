from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_forest_shared_coda import DepthAwareCoda
from test_recurrent_runtime import OracleExecutor
import test_recurrent_sglang_huginn as huginn_tests


class RemainingResidencyTests(TestCase):
    def controller(self, n=1, **kwargs):
        return ForestController(4, (1, 2), config=ForestConfig(n+1, prune_nodes=n,
            **dict(dict(residency_priority='remaining'), **kwargs)), loopfill=dict(suffix_budget=0))

    def test_progress_can_transfer_budget_but_local_control_cannot(self):
        for priority, allocation, expected in (
            ('probability', 'global', [2, 0]), ('remaining', 'global', [0, 2]),
            ('remaining', 'independent', [1, 1]),
        ):
            c = self.controller(residency_priority=priority, allocation=allocation)
            policies = [c.make_policy(Request(k, (1,), 30)) for k in ('a', 'b')]
            for p in policies:
                p.start(2)
                p.nodes[p.root].completed = 3
                for token, score in ((3, .8), (4, .7)) if p is policies[0] else ((3, .3), (4, .25)):
                    p._new(token, p.nodes[p.root], score).completed = 0 if p is policies[0] else 3
            c.prepare(policies)
            self.assertEqual([len(p.nodes)-1 for p in policies], expected)
            self.assertTrue(all(p.root in p.nodes for p in policies))
            self.assertAlmostEqual(c.pruning_trace[0]['cutoff'], .7 if priority == 'probability'
                                   else .25 if allocation == 'global' else .3)

    def test_raw_confidence_floor_does_not_stop_at_first_low_confidence_rank(self):
        c = self.controller(min_confidence=.2)
        p = c.make_policy(Request('a', (1,), 20)); p.start(2)
        p.nodes[p.root].completed = 3
        rejected = p._new(3, p.nodes[p.root], .19); rejected.completed = 3
        kept = p._new(4, p.nodes[p.root], .6)  # rank .15 < .19, raw score .6 > .2
        c.prepare((p,))
        self.assertEqual(set(p.nodes), {p.root, kept.key})
        self.assertAlmostEqual(c.pruning_trace[0]['cutoff'], .6)
        self.assertEqual(c.root_draft['eligible_request_steps'], 1)

    def test_equal_and_zero_scores_keep_ancestors_before_descendants(self):
        for weight in (0., 1.):
            c = self.controller(n=2)
            p = c.make_policy(Request('a', (1,), 20)); p.start(2)
            p.nodes[p.root].completed = 3
            child = p._new(3, p.nodes[p.root], weight); child.completed = 2
            grandchild = p._new(4, child, 1.); grandchild.completed = 2
            p._new(5, grandchild, 1.).completed = 1
            c.prepare((p,))
            self.assertEqual(set(p.nodes), {p.root, child.key, grandchild.key})

    def test_no_completed_or_ahead_of_parent_candidate_gets_a_rank(self):
        for completed in (-1, 2, 4):
            c = self.controller()
            p = c.make_policy(Request('a', (1,), 20)); p.start(2)
            p.nodes[p.root].completed = 1
            p._new(3, p.nodes[p.root], .9).completed = completed
            with self.assertRaisesRegex(ValueError, 'unfinished causal'):
                c.prepare((p,))

    def test_runtime_reclaims_pruned_rows_preserves_targets_and_conserves_work(self):
        reqs = [Request('a', (1,3,1,3), 23), Request('b', (3,4), 17, eos_ids=frozenset((9,))),
                Request('c', (5,2,1), 19)]
        reference = Runtime(OracleExecutor(prediction), 3, 3).run(reqs, lambda r: GreedyPipeline(r,4))
        for allocation, n, threshold, continuous in product(('global','independent'), (0,1,3),
                                                           (0., .2), (False,True)):
            with self.subTest(allocation=allocation, n=n, threshold=threshold, continuous=continuous):
                signatures = []
                for fast in (False,True):
                    requests = [replace(r, arrival_tick=i*11 if continuous else 0) for i,r in enumerate(reqs)]
                    executor = BoundedOracle(3*(n+1))
                    c = self.controller(n, allocation=allocation, min_confidence=threshold, fast_prepare=fast)
                    actual = Runtime(executor,3,3*(n+1)).run(requests,c.make_policy,
                        batch_policy=c,continuous=continuous)
                    self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                     {k:r.tokens for k,r in reference.requests.items()})
                    self.assertFalse(executor.nodes or executor.prompts)
                    stats = c.diagnostics()
                    for work in stats['work'].values():
                        self.assertEqual(work['outstanding'], 0)
                        self.assertEqual(work['executed'], work['committed']+work['discarded'])
                    signatures.append((stats['work'], stats['pruning']['trace']))
                self.assertEqual(signatures[0], signatures[1])

    def test_shared_coda_keeps_target_context_exact_under_progress_pruning(self):
        reqs = [Request('a',(2,3),25),Request('b',(1,4),11),Request('c',(5,6),17,arrival_tick=12)]
        reference = Runtime(huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),DepthAwareCoda(self)),
                            2,2).run(reqs,lambda r:GreedyPipeline(r,8),continuous=True)
        for allocation in ('global','independent'):
            bridge = DepthAwareCoda(self)
            executor = huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
            c = ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,
                residency_priority='remaining',allocation=allocation,branching='single',
                share_readout_cache=True),loopfill=dict(suffix_budget=0))
            actual = Runtime(executor,2,8).run(reqs,c.make_policy,batch_policy=c,continuous=True)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                             {k:r.tokens for k,r in reference.requests.items()})
            self.assertGreater(bridge.wrong_drafts,0)
            self.assertGreater(bridge.exact_reads,0)
            self.assertFalse(executor.sequences)
            self.assertEqual(sorted(executor.free),list(range(512)))

    def test_explicit_scope_and_no_silent_combination_with_root_floor(self):
        for kwargs in (dict(residency_priority='bad'), dict(residency_priority='remaining'),
                       dict(residency_priority='remaining',prune_nodes=1,reserve_root_draft=True)):
            with self.assertRaises(ValueError): ForestConfig(**kwargs)
