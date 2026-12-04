from copy import deepcopy
from dataclasses import replace
from itertools import product
from unittest import TestCase
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.runtime import Request,Runtime
from bench.recurrent.policies import GreedyPipeline
from scripts.audit_forest_probe import audit_lagging_priority
from test_recurrent_forest import prediction
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


class LaggingPriorityTests(TestCase):
    def test_budget_moves_to_lagging_request_but_not_in_local_control(self):
        for priority,allocation,expected in (('probability','global',[2,0]),
                ('lagging','global',[0,2]),('lagging','independent',[1,1])):
            c=ForestController(4,(1,2),config=ForestConfig(2,prune_nodes=1,
                residency_priority=priority,allocation=allocation),loopfill=dict(suffix_budget=0))
            a,b=[c.make_policy(Request(key,(1,),length)) for key,length in (('a',6),('b',30))]
            for p in (a,b):
                p.start(2)
                for token,score in ((3,.8),(4,.7)) if p is a else ((3,.3),(4,.25)):
                    p._new(token,p.nodes[p.root],score)
            c.prepare((a,b));c.plan((a,b))
            self.assertEqual([len(p.nodes)-1 for p in (a,b)],expected)
            self.assertTrue(all(p.root in p.nodes for p in (a,b)))
            if priority=='lagging':
                d=c.diagnostics();audit_lagging_priority(d,30)
                self.assertEqual(d['lagging_priority'],dict(passes=1,unequal_passes=1,candidates=4,downweighted=2))
                self.assertEqual(d['pruning']['trace'][0]['lagging_rank'],{'a':5,'b':29})
                for changes in (dict(passes=0),dict(unequal_passes=2),dict(candidates=1),dict(downweighted=5)):
                    bad=deepcopy(d);bad['lagging_priority'].update(changes)
                    with self.assertRaisesRegex(ValueError,'Lagging'):audit_lagging_priority(bad,30)
                bad=deepcopy(d);bad['pruning']['trace'][0]['lagging_rank']['a']=0
                with self.assertRaisesRegex(ValueError,'Lagging'):audit_lagging_priority(bad,30)

    def test_floor_uses_raw_confidence_not_progress_adjusted_rank(self):
        c=ForestController(4,(1,2),config=ForestConfig(2,prune_nodes=1,
            residency_priority='lagging',min_confidence=.2),loopfill=dict(suffix_budget=0))
        a,b=[c.make_policy(Request(key,(1,),length)) for key,length in (('a',3),('b',30))]
        for p,score in ((a,.8),(b,.1)):
            p.start(2);p._new(3,p.nodes[p.root],score)
        c.prepare((a,b))
        self.assertEqual([len(p.nodes)-1 for p in (a,b)],[1,0])
        self.assertAlmostEqual(c.pruning_trace[0]['cutoff'],.8)

    def test_b1_is_identical_in_every_physical_lane_commit_and_discard(self):
        for fast in (False,True):
            snapshots=[]
            for priority in ('probability','lagging','lagging_ties'):
                c=ForestController(4,(1,2,3),config=ForestConfig(4,prune_nodes=3,
                    branching='single',residency_priority=priority,fast_prepare=fast),loopfill=dict(suffix_budget=0))
                e=BoundedOracle(4)
                r=Runtime(e,1,4).run([Request('a',(1,2,1,2),49)],c.make_policy,batch_policy=c)
                snapshots.append(({k:(v.tokens,v.stop,v.loop_steps,v.loop_rows) for k,v in r.requests.items()},
                                  e.batches,e.commits,e.discarded,c.diagnostics()['work']))
                self.assertFalse(e.nodes or e.prompts)
            self.assertTrue(all(snapshot==snapshots[0] for snapshot in snapshots[1:]))

    def test_arrivals_eos_ancestry_and_kv_conservation_match_full_depth_ar(self):
        source=[Request('a',(1,2,1,2),31),Request('b',(3,4),19,eos_ids=frozenset((9,)),arrival_tick=5),
                Request('c',(5,2),25,arrival_tick=11)]
        for continuous,allocation,fast,n,priority in product((False,True),('global','independent'),(False,True),(1,3),('lagging','lagging_ties')):
            reqs=source if continuous else [replace(r,arrival_tick=0) for r in source]
            active=2 if continuous else 3
            ref=Runtime(OracleExecutor(prediction),active,active).run(reqs,lambda r:GreedyPipeline(r,4),continuous=continuous)
            c=ForestController(4,(1,2),config=ForestConfig(n+1,prune_nodes=n,branching='single',
                residency_priority=priority,allocation=allocation,fast_prepare=fast),loopfill=dict(suffix_budget=0))
            e=BoundedOracle(active*(n+1));r=Runtime(e,active,active*(n+1)).run(reqs,c.make_policy,batch_policy=c,continuous=continuous)
            self.assertEqual({k:v.tokens for k,v in r.requests.items()},{k:v.tokens for k,v in ref.requests.items()})
            self.assertFalse(e.nodes or e.prompts)
            for work in c.diagnostics()['work'].values():
                self.assertEqual(work['outstanding'],0)
                self.assertEqual(work['executed'],work['committed']+work['discarded'])
            audit_lagging_priority(c.diagnostics(),32)

    def test_progress_tie_breaker_can_move_zero_score_capacity(self):
        for priority,expected in (('probability',[2,0]),('lagging',[2,0]),('lagging_ties',[0,2])):
            c=ForestController(4,(1,2),config=ForestConfig(2,prune_nodes=1,residency_priority=priority),loopfill=dict(suffix_budget=0))
            a,b=[c.make_policy(Request(key,(1,),length)) for key,length in (('a',6),('b',30))]
            for p,tokens in ((a,(3,4)),(b,(5,6))):
                p.start(2)
                for token in tokens:p._new(token,p.nodes[p.root],0.)
            c.prepare((a,b));c.plan((a,b))
            self.assertEqual([len(p.nodes)-1 for p in (a,b)],expected)
            if priority=='lagging_ties':
                d=c.diagnostics();audit_lagging_priority(d,30)
                self.assertEqual(d['lagging_priority']['zero_rank_candidates'],4)
                bad=deepcopy(d);bad['lagging_priority']['zero_rank_candidates']=5
                with self.assertRaisesRegex(ValueError,'Lagging'):audit_lagging_priority(bad,30)
