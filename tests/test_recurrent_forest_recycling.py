from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


class RecyclingTests(TestCase):
    def controller(self, allocation='global', **kwargs):
        return ForestController(4, (1, 2), config=ForestConfig(4, prune_nodes=3,
            budget_scope='capacity', allocation=allocation, **kwargs), batch_capacity=4,
            loopfill=dict(suffix_budget=0))

    def test_tail_recovers_rows_and_global_can_transfer_uniform_quota(self):
        for allocation, expected in (('global', [10, 4]), ('independent', [7, 7])):
            c = self.controller(allocation)
            policies = [c.make_policy(Request(key, (2,), 40)) for key in ('a', 'b')]
            for p in policies:
                p.start(1)
                for i in range(10):
                    p._new(i+2, p.nodes[p.root], .9-i*.01 if p is policies[0] else .3-i*.01)
            c.prepare(policies)
            self.assertEqual([len(p.nodes)-1 for p in policies], expected)
            self.assertEqual(sum(map(len, c.plan(policies))), 16)
            self.assertEqual(c.pruning_trace[0]['budget'], 14)
            self.assertTrue(all(p.root in p.nodes for p in policies))

    def test_uniform_integer_remainder_rotates_and_fast_prepare_respects_limits(self):
        for fast in (False, True):
            for step in range(3):
                c = self.controller('independent', fast_prepare=fast)
                c.steps = step
                policies = [c.make_policy(Request(key, (2,), 40)) for key in ('a', 'b', 'c')]
                for p in policies:
                    p.start(1)
                    for i in range(8): p._new(i+2, p.nodes[p.root], .9-i*.01)
                c.prepare(policies)
                self.assertEqual([len(p.nodes)-1 for p in policies],
                                 [4 + ((i-step) % 3 < 1) for i in range(3)])

    def test_fixed_envelope_handles_arrivals_eos_and_completed_request_capacity(self):
        reqs = [Request('a', (1,3,1,3), 31), Request('b', (3,4), 9, eos_ids=frozenset((9,))),
                Request('c', (5,2,1), 17), Request('d', (2,7), 24)]
        for allocation, fast, continuous, n in product(('global','independent'), (False,True), (False,True), (0,3)):
            with self.subTest(allocation=allocation, fast=fast, continuous=continuous, n=n):
                requests = [replace(r,arrival_tick=i*9 if continuous else 0) for i,r in enumerate(reqs)]
                executor = BoundedOracle(4*(n+1))
                c = ForestController(4,(1,2), config=ForestConfig(n+1, prune_nodes=n,
                    budget_scope='capacity', allocation=allocation, fast_prepare=fast),
                    batch_capacity=4, loopfill=dict(indexed=True))
                actual = Runtime(executor,4,4*(n+1)).run(requests,c.make_policy,batch_policy=c,continuous=continuous)
                reference = Runtime(OracleExecutor(prediction),4,4).run(reqs,lambda r:GreedyPipeline(r,4))
                self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                 {k:r.tokens for k,r in reference.requests.items()})
                self.assertLessEqual(actual.max_width,4*(n+1))
                self.assertFalse(executor.nodes or executor.prompts)
                stats=c.diagnostics()
                for w in stats['work'].values():
                    self.assertEqual(w['outstanding'],0)
                    self.assertEqual(w['executed'],w['committed']+w['discarded'])
                for event in stats['pruning']['trace']:
                    self.assertEqual(event['budget']+len(event['per_request']),4*(n+1))
                self.assertTrue(any(len(e['per_request'])<4 for e in stats['pruning']['trace']))

    def test_capacity_must_be_explicit_and_not_inferred_from_first_arrival(self):
        cfg=ForestConfig(4,prune_nodes=3,budget_scope='capacity')
        for value in (None,0,-1,True,1.5):
            with self.assertRaises(ValueError): ForestController(4,(1,2),config=cfg,batch_capacity=value)
        for kwargs in (dict(budget_scope='wrong'),dict(budget_scope='capacity')):
            with self.assertRaises(ValueError): ForestConfig(**kwargs)
        c=self.controller()
        policies=[c.make_policy(Request(str(i),(2,),10)) for i in range(5)]
        for p in policies:p.start(1)
        with self.assertRaisesRegex(ValueError,'exceed'):c.prepare(policies)
