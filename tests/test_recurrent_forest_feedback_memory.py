from dataclasses import replace
from itertools import product
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Lane, Readout, Request, Runtime
from test_recurrent_forest_depth_feedback import DepthOracle, prediction
from test_recurrent_runtime import OracleExecutor
from test_recurrent_forest_shared_coda import DepthAwareCoda
import test_recurrent_sglang_huginn as huginn_tests


class FeedbackMemoryTests(TestCase):
    def controller(self, n=3, **kwargs):
        return ForestController(4,(1,2,3),config=ForestConfig(n+1,prune_nodes=n,
            **(dict(branching='single',feedback_decay=.5)|kwargs)),loopfill=dict(suffix_budget=0))

    def test_history_decays_only_on_new_feedback_and_never_overwrites_higher_observation(self):
        c=self.controller();p=c.make_policy(Request('a',(1,),20));p.start(2)
        root=p.nodes[p.root];root.completed=1
        p._shallow(root,Readout(3,((3,.9),(4,.05))))
        old=p.nodes[root.children[3]];old.completed=1
        root.completed=2;p._shallow(root,Readout(5,((5,.8),(6,.1))))
        self.assertEqual(old.weight,.45)
        c.prepare((p,));c.prepare((p,))
        self.assertEqual(old.weight,.45)
        root.completed=3;p._shallow(root,Readout(5,((5,.7),(6,.1))))
        self.assertEqual(old.weight,.225)
        self.assertEqual(p.nodes[root.children[5]].weight,.7)
        self.assertEqual(p.feedback_memory['raised_zero_edges'],2)
        self.assertEqual(p.feedback_memory['raised_computed_edges'],2)

    def test_memory_can_transfer_global_quota_but_local_control_preserves_its_cap(self):
        for decay,allocation,floor,expected in ((None,'global',False,[1,1]),(.5,'global',False,[2,0]),
                                               (.5,'global',True,[1,1]),(.5,'independent',False,[1,1])):
            c=self.controller(1,feedback_decay=decay,allocation=allocation,reserve_root_draft=floor)
            a,b=[c.make_policy(Request(k,(1,),20)) for k in ('a','b')]
            for p in (a,b):p.start(2);p.nodes[p.root].completed=1
            a._shallow(a.nodes[a.root],Readout(3,((3,.9),(4,.05))))
            a.nodes[a.nodes[a.root].children[3]].completed=1
            a.nodes[a.root].completed=2
            a._shallow(a.nodes[a.root],Readout(5,((5,.8),(6,.1))))
            b._shallow(b.nodes[b.root],Readout(3,((3,.3),(4,.2))))
            c.prepare((a,b))
            self.assertEqual([len(p.nodes)-1 for p in (a,b)],expected)
            self.assertTrue(all(p.root in p.nodes for p in (a,b)))
            if floor:
                self.assertEqual(c.root_draft['lost_request_steps'],0)
                self.assertEqual(c.root_draft['protected_request_steps'],2)

    def test_suffix_frequency_is_not_draft_history_and_eviction_clears_tracking(self):
        c=self.controller();p=c.make_policy(Request('a',(1,),20));p.start(2)
        root=p.nodes[p.root];suffix=p._new(9,root,.9,origin=('suffix',None,None))
        root.completed=1;p._shallow(root,Readout(3,((3,.9),(4,.05))))
        self.assertEqual(suffix.weight,0.)
        old=p.nodes[root.children[3]]
        root.completed=2;p._shallow(root,Readout(5,((5,.8),(6,.1))))
        self.assertIn(old.key,p._memory_supported)
        p.keep({root.key})
        self.assertFalse(p._memory_supported)
        self.assertNotIn(p._new(3,root,.8).key,p._memory_supported)

    def test_target_match_records_actual_progress_without_early_commit(self):
        c=self.controller();p=c.make_policy(Request('a',(1,),20));p.start(2)
        root=p.nodes[p.root];root.completed=1
        p._shallow(root,Readout(3,((3,.9),(4,.05))))
        old=p.nodes[root.children[3]];old.completed=1
        root.completed=2;p._shallow(root,Readout(5,((5,.8),(6,.1))))
        self.assertEqual(p.output,[2]);self.assertEqual(p.feedback_memory['matched_children'],0)
        root.completed=3;p.executed_cells=4
        p.step((Lane(root.key,root.parent,root.position,root.token,3,'target',1),),{root.key:Readout(3)})
        self.assertEqual(p.feedback_memory['matched_children'],1)
        self.assertEqual(p.feedback_memory['matched_progress'],1)
        self.assertEqual(p.output,[2,3])

    def test_nonmonotonic_drafts_keep_exact_targets_and_conserve_work(self):
        requests=[Request('a',(1,3,1),25),Request('b',(4,5),17,eos_ids=frozenset((7,))),
                  Request('c',(3,9),21)]
        raised=matched=0
        for (depth,depths),allocation,branching,continuous,threshold in product(
            ((4,(1,2,3)),(32,(8,16))),('global','independent'),('single','all'),(False,True),(0.,.2)):
            with self.subTest(depth=depth,allocation=allocation,branching=branching,continuous=continuous):
                runs=[]
                for events in (False,True):
                    cfg=ForestConfig(4,prune_nodes=3,branching=branching,feedback_decay=.5,
                        allocation=allocation,min_confidence=threshold,event_accounting=events,fast_prepare=True)
                    c=ForestController(depth,depths,config=cfg,loopfill=dict(suffix_budget=0))
                    e=DepthOracle(12)
                    rs=[replace(r,arrival_tick=i*7 if continuous else 0) for i,r in enumerate(requests)]
                    actual=Runtime(e,3,12).run(rs,c.make_policy,batch_policy=c,continuous=continuous)
                    expected=Runtime(OracleExecutor(prediction),3,3).run(requests,lambda r:GreedyPipeline(r,depth))
                    self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                                     {k:r.tokens for k,r in expected.requests.items()})
                    report=c.diagnostics();runs.append((e.batches,report['work'],report['feedback_memory']))
                    self.assertFalse(e.nodes or e.prompts)
                    self.assertTrue(all(not p._memory_supported for p in c.trees.values()))
                    for w in report['work'].values():
                        self.assertEqual(w['outstanding'],0)
                        self.assertEqual(w['executed'],w['committed']+w['discarded'])
                    raised+=sum(m['raised_computed_edges'] for m in report['feedback_memory'].values())
                    matched+=sum(m['matched_children'] for m in report['feedback_memory'].values())
                self.assertEqual(runs[0],runs[1])
        self.assertGreater(raised,0);self.assertGreater(matched,0)

    def test_decay_is_bounded_explicit_and_not_combined_with_winner_only(self):
        for decay in (True,0,1,-.1,1.1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):self.controller(feedback_decay=decay)
        with self.assertRaises(ValueError):ForestConfig(feedback_decay=.5)
        with self.assertRaises(ValueError):self.controller(winner_only_feedback=True,min_confidence=1e-12)

    def test_shared_coda_targets_use_exact_ancestors_with_memory_and_arrivals(self):
        reqs=[Request('a',(2,3),25),Request('b',(1,4),11),Request('c',(5,6),17,arrival_tick=12)]
        reference=Runtime(huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),DepthAwareCoda(self)),
            2,2).run(reqs,lambda r:GreedyPipeline(r,8),continuous=True)
        for allocation,floor in (('global',False),('global',True),('independent',False)):
            bridge=DepthAwareCoda(self);executor=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
            c=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,feedback_decay=.5,
                branching='single',event_accounting=True,allocation=allocation,reserve_root_draft=floor,
                share_readout_cache=True),
                loopfill=dict(suffix_budget=0))
            actual=Runtime(executor,2,8).run(reqs,c.make_policy,batch_policy=c,continuous=True)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                             {k:r.tokens for k,r in reference.requests.items()})
            self.assertGreater(bridge.wrong_drafts,0);self.assertGreater(bridge.exact_reads,0)
            self.assertFalse(executor.sequences)
            self.assertEqual(sorted(executor.free),list(range(512)))
            if floor:self.assertEqual(c.root_draft['lost_request_steps'],0)
