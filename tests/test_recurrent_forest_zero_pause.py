from copy import deepcopy
from dataclasses import replace
from itertools import product
from unittest import TestCase
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request,Runtime,Readout
from scripts.audit_forest_probe import audit_zero_pause
from test_recurrent_forest import prediction
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


class SwitchingOracle(BoundedOracle):
    """A shallow winner flips away at R2, then back at R3 before target R4."""
    def advance(self,batch):
        result=super().advance(batch)
        for lane in batch:
            if lane.readout=='draft':
                prefix=self.nodes[lane.key][0]
                gold=prediction(prefix,'target').token
                wrong,other=(gold+1)%67,(gold+2)%67
                first,second=(wrong,other) if lane.loop+1==2 else (gold,wrong)
                result[lane.key]=Readout(first,((first,.9),(second,.1)))
        return result


class ZeroPauseTests(TestCase):
    def controller(self,n=3,threshold=1,**kwargs):
        return ForestController(4,(1,2,3),config=ForestConfig(n+1,prune_nodes=n,
            branching='single',pause_zero_min_active=threshold,**kwargs),loopfill=dict(suffix_budget=0))

    def test_same_node_resumes_its_saved_loop_after_later_feedback(self):
        c=self.controller();p=c.make_policy(Request('a',(1,),30));p.start(2)
        root=p.nodes[p.root];root.completed=2
        child=p._new(3,root,0.);child.completed=1
        grand=p._new(5,child,1.);grand.completed=1
        p.executed_cells=sum(node.completed for node in p.nodes.values())
        c.prepare((p,));first=c.plan((p,))[0]
        self.assertEqual([lane.key for lane in first],[p.root])
        self.assertIs(p.nodes[child.key],child);self.assertEqual(child.completed,1)
        p._shallow(root,Readout(3,((3,.9),(4,.1))))
        c.prepare((p,));second=c.plan((p,))[0]
        by_key={lane.key:lane for lane in second}
        self.assertIn(child.key,by_key);self.assertIn(grand.key,by_key)
        self.assertEqual(by_key[child.key].loop,1);self.assertEqual(by_key[grand.key].loop,1)
        self.assertIs(p.nodes[child.key],child)
        d=c.diagnostics();self.assertEqual(d['zero_pause']['resumed_nodes'],2)
        self.assertEqual(d['zero_pause']['resume_progress'],2);audit_zero_pause(d,4)
        for change in (dict(paused_cells=0),dict(resumed_nodes=3),dict(resume_progress=7),dict(active_steps=3)):
            bad=deepcopy(d);bad['zero_pause'].update(change)
            with self.assertRaisesRegex(ValueError,'Zero-pause'):audit_zero_pause(bad,4)

    def test_falling_active_count_restores_zero_candidates_without_target_lookup(self):
        c=self.controller(threshold=2)
        policies=[c.make_policy(Request(k,(1,),30)) for k in ('a','b')]
        for p in policies:p.start(2)
        child=policies[0]._new(3,policies[0].nodes[policies[0].root],0.)
        c.prepare(policies);groups=c.plan(policies)
        self.assertNotIn(child.key,{lane.key for g in groups for lane in g})
        c.prepare(policies[:1]);groups=c.plan(policies[:1])
        self.assertIn(child.key,{lane.key for g in groups for lane in g})
        self.assertEqual(c.diagnostics()['zero_pause']['active_steps'],1)
        self.assertEqual(c.resumed_nodes,1)

    def test_b1_below_threshold_has_identical_physical_lanes_and_work(self):
        snapshots=[]
        for threshold in (None,32):
            c=self.controller(threshold=threshold,fast_prepare=True,event_accounting=True)
            e=SwitchingOracle(4)
            r=Runtime(e,1,4).run([Request('a',(1,2,1,2),41)],c.make_policy,batch_policy=c)
            snapshots.append(({k:v.tokens for k,v in r.requests.items()},e.batches,e.commits,e.discarded,c.diagnostics()['work']))
            self.assertFalse(e.nodes or e.prompts)
        self.assertEqual(snapshots[0],snapshots[1])

    def test_target_equivalence_eos_kv_and_resumed_cached_progress(self):
        source=[Request('a',(1,2,1,2),31),Request('b',(3,4),19,eos_ids=frozenset((9,)),arrival_tick=5),
                Request('c',(5,2),25,arrival_tick=11)]
        progress=[];paused=[]
        for continuous,allocation,fast,n in product((False,True),('global','independent'),(False,True),(1,3)):
            reqs=source if continuous else [replace(r,arrival_tick=0) for r in source]
            active=2 if continuous else 3
            ref=Runtime(OracleExecutor(prediction),active,active).run(reqs,lambda r:GreedyPipeline(r,4),continuous=continuous)
            c=self.controller(n=n,threshold=2,allocation=allocation,fast_prepare=fast,event_accounting=True)
            e=SwitchingOracle(active*(n+1))
            r=Runtime(e,active,active*(n+1),quiet_window=1).run(reqs,c.make_policy,batch_policy=c,continuous=continuous)
            self.assertEqual({k:v.tokens for k,v in r.requests.items()},{k:v.tokens for k,v in ref.requests.items()})
            self.assertFalse(e.nodes or e.prompts)
            d=c.diagnostics();audit_zero_pause(d,4);progress.append(d['zero_pause']['resume_progress'])
            paused.append(d['paused_node_steps'])
            for work in d['work'].values():
                self.assertEqual(work['outstanding'],0)
                self.assertEqual(work['executed'],work['committed']+work['discarded'])
        self.assertGreater(max(progress),0)
        self.assertGreater(max(paused),0)

    def test_invalid_unbounded_or_conflicting_pause_modes_are_rejected(self):
        for threshold in (0,True,1.5):
            with self.assertRaises(ValueError):self.controller(threshold=threshold)
        for changes in (dict(min_confidence=1e-12),dict(residency_priority='remaining'),dict(budget_scope='capacity')):
            with self.assertRaises(ValueError):self.controller(**changes)
        with self.assertRaises(ValueError):ForestConfig(pause_zero_min_active=32)

    def test_shared_huginn_coda_and_quiet_boundaries_keep_target_context(self):
        import test_recurrent_sglang_huginn as h
        from test_recurrent_forest_shared_coda import DepthAwareCoda
        reqs=[Request('a',(2,3),25),Request('b',(1,4),11),Request('c',(5,6),17)]
        ref=Runtime(h.HuginnTimelineTests.executor(8,512,(2,4,8),DepthAwareCoda(self)),3,3).run(
            reqs,lambda r:GreedyPipeline(r,8))
        for allocation,window in product(('global','independent'),(1,8)):
            bridge=DepthAwareCoda(self)
            e=h.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
            c=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,branching='single',
                allocation=allocation,pause_zero_min_active=2,share_readout_cache=True,
                event_accounting=True,fast_prepare=True),loopfill=dict(suffix_budget=0))
            result=Runtime(e,3,12,quiet_window=window).run(reqs,c.make_policy,batch_policy=c)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()},{k:r.tokens for k,r in ref.requests.items()})
            audit_zero_pause(c.diagnostics(),8)
            self.assertFalse(e.sequences or e.request_coda_groups)
            self.assertEqual(sorted(e.free),list(range(512)))

    def test_conditional_head_with_shadow_keeps_targets_even_when_sure_draft_is_wrong(self):
        class UncertainEarly(SwitchingOracle):
            def advance(self,batch):
                result=super().advance(batch)
                for lane in batch:
                    if lane.readout=='draft' and lane.loop==0:
                        first,second=result[lane.key].top
                        result[lane.key]=Readout(first[0],((first[0],.6),second))
                return result
        reqs=[Request('a',(1,2,1,2),31),Request('b',(3,4),25)]
        ref=Runtime(OracleExecutor(prediction),2,2).run(reqs,lambda r:GreedyPipeline(r,4))
        for allocation in ('global','independent'):
            c=self.controller(threshold=2,allocation=allocation,skip_feedback_confidence=.8,
                              event_accounting=True,fast_prepare=True)
            e=UncertainEarly(8)
            result=Runtime(e,2,8).run(reqs,c.make_policy,batch_policy=c)
            self.assertEqual({k:r.tokens for k,r in result.requests.items()},{k:r.tokens for k,r in ref.requests.items()})
            d=c.diagnostics();audit_zero_pause(d,4)
            self.assertGreater(sum(v['skipped'] for gates in d['readout_gates'].values() for v in gates.values()),0)
            self.assertGreater(d['zero_pause']['resume_progress'],0)
            self.assertFalse(e.nodes or e.prompts)
