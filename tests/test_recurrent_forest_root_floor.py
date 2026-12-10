from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor
from test_recurrent_forest_shared_coda import DepthAwareCoda
import test_recurrent_sglang_huginn as huginn_tests


class RootDraftFloorTests(TestCase):
    def test_floor_preserves_one_weak_request_but_leaves_the_rest_global(self):
        for floor, expected, lost in ((False,[6,0],1),(True,[5,1],0)):
            c=ForestController(4,(1,2),config=ForestConfig(4,prune_nodes=3,
                reserve_root_draft=floor),loopfill=dict(suffix_budget=0))
            a,b=[c.make_policy(Request(key,(1,),30)) for key in ('a','b')]
            for p in (a,b):
                p.start(2)
                for i in range(8):p._new(i+3,p.nodes[p.root],(.9 if p is a else .1)-i*.01)
            c.prepare((a,b))
            self.assertEqual([len(p.nodes)-1 for p in (a,b)],expected)
            self.assertEqual(c.root_draft['lost_request_steps'],lost)
            self.assertEqual(c.root_draft['protected_request_steps'],2 if floor else 0)
            self.assertEqual(sum(map(len,c.plan((a,b)))),8)
            if floor:
                self.assertEqual(set(b.nodes[b.root].children),{3})
                self.assertAlmostEqual(c.pruning_trace[0]['cutoff'],.1)

    def test_threshold_and_unavailable_drafts_never_get_artificial_rows(self):
        c=ForestController(4,(1,2),config=ForestConfig(3,prune_nodes=2,
            reserve_root_draft=True,min_confidence=.2),loopfill=dict(suffix_budget=0))
        a,b,d=[c.make_policy(Request(key,(1,),30)) for key in ('a','b','d')]
        for p in (a,b,d):p.start(2)
        for i in range(7):a._new(i+3,a.nodes[a.root],.9-i*.01)
        b._new(3,b.nodes[b.root],.1)
        c.prepare((a,b,d))
        self.assertEqual([len(p.nodes)-1 for p in (a,b,d)],[6,0,0])
        self.assertEqual(c.root_draft['eligible_request_steps'],1)
        self.assertEqual(c.root_draft['lost_request_steps'],0)

    def test_floor_keeps_exact_targets_and_releases_state_with_eos_and_arrivals(self):
        reqs=[Request('a',(1,3,1,3),27),Request('b',(3,4),13,eos_ids=frozenset((9,))),
              Request('c',(5,2,1),18,arrival_tick=31)]
        reference=Runtime(OracleExecutor(prediction),2,2).run(reqs,lambda r:GreedyPipeline(r,4),continuous=True)
        for fast,scope,n in product((False,True),('active','capacity'),(1,3)):
            c=ForestController(4,(1,2),config=ForestConfig(n+1,prune_nodes=n,
                reserve_root_draft=True,fast_prepare=fast,budget_scope=scope),batch_capacity=2,
                loopfill=dict(indexed=True))
            executor=BoundedOracle(2*(n+1))
            actual=Runtime(executor,2,2*(n+1)).run(reqs,c.make_policy,batch_policy=c,continuous=True)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                             {k:r.tokens for k,r in reference.requests.items()})
            self.assertFalse(executor.nodes or executor.prompts)
            stats=c.diagnostics()
            self.assertEqual(stats['pruning']['root_draft']['lost_request_steps'],0)
            for w in stats['work'].values():
                self.assertEqual(w['outstanding'],0)
                self.assertEqual(w['executed'],w['committed']+w['discarded'])

    def test_shared_coda_target_prefixes_remain_exact_under_protection(self):
        reqs=[Request('a',(2,3),25),Request('b',(1,4),11),Request('c',(5,6),17,arrival_tick=12)]
        ref_bridge=DepthAwareCoda(self)
        reference=Runtime(huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),ref_bridge),2,2).run(
            reqs,lambda r:GreedyPipeline(r,8),continuous=True)
        bridge=DepthAwareCoda(self);executor=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
        c=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,reserve_root_draft=True,
            branching='single',share_readout_cache=True),loopfill=dict(suffix_budget=0))
        actual=Runtime(executor,2,8).run(reqs,c.make_policy,batch_policy=c,continuous=True)
        self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                         {k:r.tokens for k,r in reference.requests.items()})
        self.assertGreater(bridge.wrong_drafts,0)
        self.assertGreater(bridge.exact_reads,0)
        self.assertFalse(executor.sequences)
        self.assertEqual(sorted(executor.free),list(range(512)))

    def test_invalid_floors_cannot_exceed_budget_or_change_local_controls(self):
        for kwargs in (dict(reserve_root_draft=True),dict(cells_per_request=1,prune_nodes=0,reserve_root_draft=True),
                       dict(cells_per_request=4,prune_nodes=3,allocation='independent',reserve_root_draft=True),
                       dict(reserve_root_draft=1),dict(reserve_root_draft=True,prune_nodes='3')):
            with self.assertRaises(ValueError):ForestConfig(**kwargs)
