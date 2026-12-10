from copy import deepcopy
from dataclasses import replace
from itertools import product
from unittest import TestCase
from bench.recurrent.forest import ForestConfig,ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request,Runtime,Readout
from scripts.audit_forest_probe import audit_zero_pause
from test_recurrent_forest_zero_pause import SwitchingOracle
from test_recurrent_forest import prediction
from test_recurrent_runtime import OracleExecutor


def controller(threshold=1,**kw):
    return ForestController(4,(1,2,3),config=ForestConfig(6,prune_nodes=5,
        branching='single',pause_zero_min_active=threshold,pause_competition_margin=.125,**kw),
        loopfill=dict(suffix_budget=0))


class CompetitionPauseTests(TestCase):
    def test_positive_weaker_path_pauses_then_resumes_the_same_cached_node(self):
        c=controller();p=c.make_policy(Request('a',(1,),30));p.start(2)
        root=p.nodes[p.root];root.completed=2
        weak=p._new(3,root,.1);weak.completed=1
        strong=p._new(4,root,.9);strong.completed=1
        grand=p._new(5,weak,1.);grand.completed=1
        p.executed_cells=sum(n.completed for n in p.nodes.values())
        c.prepare((p,));first=c.plan((p,))[0]
        self.assertEqual({lane.key for lane in first},{root.key,strong.key})
        self.assertIs(p.nodes[weak.key],weak);self.assertEqual(weak.completed,1)
        d=c.diagnostics();audit_zero_pause(d,4)
        self.assertEqual(d['competition_pause']['positive_node_steps'],3)
        self.assertEqual(d['competition_pause']['rejected_positive_node_steps'],2)
        self.assertGreater(d['competition_pause']['trace'][0]['witnesses'][0]['path_score'],0)
        p._shallow(root,Readout(3,((3,.9),(4,.1))))
        c.prepare((p,));second={lane.key:lane for lane in c.plan((p,))[0]}
        self.assertIn(weak.key,second);self.assertIn(grand.key,second)
        self.assertNotIn(strong.key,second)
        self.assertEqual(second[weak.key].loop,1);self.assertIs(p.nodes[weak.key],weak)
        self.assertEqual(c.diagnostics()['zero_pause']['resume_progress'],2)
        audit_zero_pause(c.diagnostics(),4)

    def test_relative_gap_is_path_cumulative_and_ancestor_closed(self):
        c=controller();p=c.make_policy(Request('a',(1,),30));p.start(2)
        root=p.nodes[p.root]
        first=p._new(3,root,.91);p._new(4,root,1.)
        second=p._new(5,first,.91);p._new(6,first,1.)
        c.prepare((p,));chosen={x.key for x in c.plan((p,))[0]}
        self.assertIn(first.key,chosen)
        self.assertNotIn(second.key,chosen)  # .91**2 < exp(-.125)
        for key in chosen:
            n=p.nodes[key]
            self.assertTrue(n.parent is None or n.parent in chosen)
        audit_zero_pause(c.diagnostics(),4)

    def test_no_second_request_means_no_new_physical_behavior_below_threshold(self):
        snapshots=[]
        for enable in (False,True):
            cfg=ForestConfig(4,prune_nodes=3,branching='single',event_accounting=True,fast_prepare=True,
                            pause_zero_min_active=32 if enable else None,pause_competition_margin=.125 if enable else None)
            c=ForestController(4,(1,2,3),config=cfg,loopfill=dict(suffix_budget=0))
            e=SwitchingOracle(4)
            result=Runtime(e,1,4).run([Request('a',(1,2,1,2),31)],c.make_policy,batch_policy=c)
            snapshots.append((e.batches,e.commits,e.discarded,{k:r.tokens for k,r in result.requests.items()},c.diagnostics()['work']))
            audit_zero_pause(c.diagnostics(),4)
        self.assertEqual(*snapshots)

    def test_outputs_eos_arrivals_kv_and_work_conservation_with_positive_competition(self):
        class FlipBack(SwitchingOracle):
            def advance(self,batch):
                values=super().advance(batch)
                for lane in batch:
                    if lane.readout=='draft':
                        prefix=self.nodes[lane.key][0];gold=prediction(prefix,'target').token
                        wrong=(gold+1)%67
                        a,b=(wrong,gold) if lane.loop+1==2 else (gold,wrong)
                        values[lane.key]=Readout(a,((a,.9),(b,.1)))
                return values
        sources=[Request('a',(1,2),31),Request('b',(3,4),25,eos_ids=frozenset((9,)),arrival_tick=5),
                 Request('c',(5,2),19,arrival_tick=11)]
        rejected=[];resumes=[]
        for continuous,allocation,window in product((False,True),('global','independent'),(1,8)):
            if continuous and window>1:
                continue  # Runtime intentionally restricts quiet reuse to fixed admission.
            requests=sources if continuous else [replace(r,arrival_tick=0) for r in sources]
            active=2 if continuous else 3
            c=controller(threshold=2,allocation=allocation,fast_prepare=True,event_accounting=True)
            e=FlipBack(active*6)
            actual=Runtime(e,active,active*6,quiet_window=window).run(requests,c.make_policy,batch_policy=c,continuous=continuous)
            expected=Runtime(OracleExecutor(prediction),active,active).run(requests,lambda r:GreedyPipeline(r,4),continuous=continuous)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},{k:r.tokens for k,r in expected.requests.items()})
            self.assertFalse(e.nodes or e.prompts)
            d=c.diagnostics();audit_zero_pause(d,4)
            rejected.append(d['competition_pause']['rejected_positive_node_steps']);resumes.append(d['zero_pause']['resume_progress'])
            for w in d['work'].values():
                self.assertEqual(w['outstanding'],0);self.assertEqual(w['executed'],w['committed']+w['discarded'])
        self.assertGreater(max(rejected),0);self.assertGreater(max(resumes),0)

    def test_huginn_shared_coda_and_quiet_windows_release_every_owned_slot(self):
        import test_recurrent_sglang_huginn as h
        from test_recurrent_forest_shared_coda import DepthAwareCoda
        requests=[Request('a',(2,3),25),Request('b',(1,4),11),Request('c',(5,6),17)]
        expected=Runtime(h.HuginnTimelineTests.executor(8,512,(2,4,8),DepthAwareCoda(self)),3,3).run(
            requests,lambda r:GreedyPipeline(r,8))
        coalesced=[]
        for allocation,window in product(('global','independent'),(1,8)):
            e=h.HuginnTimelineTests.executor(8,512,(2,4,8),DepthAwareCoda(self))
            c=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,branching='single',
                allocation=allocation,pause_zero_min_active=2,pause_competition_margin=.125,
                readout_depths=(4,),share_readout_cache=True,event_accounting=True,fast_prepare=True),loopfill=dict(suffix_budget=0))
            actual=Runtime(e,3,12,quiet_window=window).run(requests,c.make_policy,batch_policy=c)
            coalesced.append(actual.coalesced_forwards)
            self.assertEqual({k:r.tokens for k,r in actual.requests.items()},
                             {k:r.tokens for k,r in expected.requests.items()})
            audit_zero_pause(c.diagnostics(),8)
            self.assertFalse(e.sequences or e.request_coda_groups)
            self.assertEqual(sorted(e.free),list(range(512)))
        self.assertGreater(max(coalesced),0)

    def test_low_active_release_resumes_positive_cached_paths(self):
        c=controller(threshold=2);ps=[c.make_policy(Request(k,(1,),30)) for k in ('a','b')]
        for p in ps:p.start(2)
        weak=ps[0]._new(3,ps[0].nodes[ps[0].root],.1);weak.completed=1
        ps[0]._new(4,ps[0].nodes[ps[0].root],.9)
        c.prepare(ps);self.assertNotIn(weak.key,{x.key for g in c.plan(ps) for x in g})
        c.prepare(ps[:1]);rows={x.key:x for x in c.plan(ps[:1])[0]}
        self.assertEqual(rows[weak.key].loop,1)
        self.assertIs(ps[0].nodes[weak.key],weak)

    def test_invalid_config_and_tampered_positive_witnesses_are_rejected(self):
        for margin in (-.1,float('inf'),float('nan'),True):
            with self.assertRaises(ValueError):ForestConfig(4,prune_nodes=3,pause_zero_min_active=2,pause_competition_margin=margin)
        with self.assertRaises(ValueError):ForestConfig(4,prune_nodes=3,pause_competition_margin=.125)
        c=controller();p=c.make_policy(Request('a',(1,),30));p.start(2)
        p._new(3,p.nodes[p.root],.1);p._new(4,p.nodes[p.root],.9)
        c.prepare((p,));c.plan((p,));d=c.diagnostics();audit_zero_pause(d,4)
        for key,value in [('passes',0),('positive_node_steps',0),('rejected_positive_node_steps',99)]:
            bad=deepcopy(d);bad['competition_pause'][key]=value
            with self.assertRaisesRegex(ValueError,'Competition-pause'):audit_zero_pause(bad,4)
        for key,value in [('path_score',0.),('relative_score',1.),('edges',[[.9,.1]]),('completed',4)]:
            bad=deepcopy(d);bad['competition_pause']['trace'][0]['witnesses'][0][key]=value
            with self.assertRaisesRegex(ValueError,'Competition-pause'):audit_zero_pause(bad,4)
