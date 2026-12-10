from dataclasses import replace
from itertools import product
import random
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Request, Runtime
from test_recurrent_forest import prediction
from test_recurrent_forest_pruning import BoundedOracle
from test_recurrent_runtime import OracleExecutor


class LocalQuotaBorrowingTests(TestCase):
    def controller(self, **kwargs):
        return ForestController(4,(1,2),config=ForestConfig(4,prune_nodes=3,
            reserve_local_budget=True,**kwargs),loopfill=dict(suffix_budget=0))

    def test_gates_apply_to_extra_candidates_even_below_global_capacity(self):
        for mode,fast in product(('all','positive','lagging','lagging_positive'),(False,True)):
            c=self.controller(borrow_policy=mode,fast_prepare=fast)
            a,b=[c.make_policy(Request(k,(1,),budget)) for k,budget in (('a',20),('b',30))]
            for p in (a,b):p.start(2)
            for i,w in enumerate((.9,.8,.7,.6,0)):a._new(i+3,a.nodes[a.root],w)
            c.prepare((a,b))
            expected={'all':5,'positive':4,'lagging':3,'lagging_positive':3}[mode]
            self.assertEqual([len(p.nodes)-1 for p in (a,b)],[expected,0])
            # Reserved local candidates survive even when their scores are zero.
            for n in a.nodes.values():n.weight=0
            c.prepare((a,b))
            self.assertEqual(len(a.nodes)-1,5 if mode=='all' else 3)
            if 'positive' in mode:self.assertEqual(c.borrowing_gates['accepted_nonpositive'],0)

    def test_progress_gate_changes_after_observed_outputs_and_all_ties_can_borrow(self):
        c=self.controller(borrow_policy='lagging',fast_prepare=True)
        a,b=[c.make_policy(Request(k,(1,),30)) for k in ('a','b')]
        for p in (a,b):p.start(2)
        for i in range(5):a._new(i+3,a.nodes[a.root],.9-i*.1)
        c.prepare((a,b));self.assertEqual(len(a.nodes)-1,5)
        a._append(5)  # Observed progress now makes a ahead of b.
        c.prepare((a,b));self.assertEqual(len(a.nodes)-1,3)
        self.assertEqual(c.borrowing_gates['rejected_ahead'],2)
        b._append(5)  # Equal remaining budgets: both eligible again.
        for i in range(2):a._new(i+10,a.nodes[a.root],.7-i*.1)
        c.prepare((a,b));self.assertEqual(len(a.nodes)-1,5)

    def test_positive_gate_ranks_path_support_and_preserves_zero_score_base(self):
        c=self.controller(borrow_policy='positive')
        a,b=[c.make_policy(Request(k,(1,),30)) for k in ('a','b')]
        for p in (a,b):p.start(2)
        parent=a._new(3,a.nodes[a.root],0)
        for i in range(5):a._new(i+4,parent,1.)
        c.prepare((a,b))
        self.assertEqual(len(a.nodes)-1,3)
        self.assertEqual(c.borrowing_gates['accepted'],0)
        self.assertGreater(c.borrowing_gates['rejected_nonpositive'],0)

    def test_gates_preserve_exact_work_across_fast_and_quiet_execution(self):
        reqs=[Request('a',(1,3,1,3),27),Request('b',(3,4),13,eos_ids=frozenset((9,))),Request('c',(5,2,1),18)]
        ref=Runtime(OracleExecutor(prediction),3,3).run(reqs,lambda r:GreedyPipeline(r,32))
        for mode in ('positive','lagging','lagging_positive'):
            works=[];fast_traces=[]
            for fast,window in ((False,1),(True,1),(True,8)):
                c=ForestController(32,(8,16),config=ForestConfig(4,prune_nodes=3,reserve_local_budget=True,
                    borrow_policy=mode,fast_prepare=fast,fast_plan=True,event_accounting=True),loopfill=dict(indexed=True))
                ex=BoundedOracle(12)
                r=Runtime(ex,3,12,quiet_window=window).run(reqs,c.make_policy,batch_policy=c)
                self.assertEqual({k:v.tokens for k,v in r.requests.items()},{k:v.tokens for k,v in ref.requests.items()})
                self.assertFalse(ex.nodes or ex.prompts)
                works.append((ex.batches,c.diagnostics()['work'],c.pruning_trace))
                if fast:fast_traces.append((c.borrowing_gates,c.borrowing_selection,c.unpruned_prepares))
            self.assertEqual(works[0],works[1]);self.assertEqual(works[1],works[2])
            self.assertEqual(*fast_traces)

    def test_available_local_quota_cannot_be_taken_by_stronger_requests(self):
        c=self.controller()
        a,b=[c.make_policy(Request(k,(1,),20)) for k in ('a','b')]
        for p,weight in ((a,.9),(b,.1)):
            p.start(2)
            for i in range(8):p._new(i+3,p.nodes[p.root],weight-i*.01)
        c.prepare((a,b))
        self.assertEqual([len(p.nodes)-1 for p in (a,b)],[3,3])
        self.assertEqual(c.borrowing_selection,dict(passes=1,budget=6,reserved=6,borrowed=0,recipients=0,unused=0))

    def test_only_unused_quota_moves_by_score_and_keeps_ancestor_closure(self):
        c=self.controller()
        a,b,d=[c.make_policy(Request(k,(1,),20)) for k in ('a','b','d')]
        for p,weights in ((a,[.99]*8),(b,[.5]*8),(d,[.8])):
            p.start(2);parent=p.nodes[p.root]
            for i,w in enumerate(weights):parent=p._new(i+3,parent,w)
        c.prepare((a,b,d))
        self.assertEqual([len(p.nodes)-1 for p in (a,b,d)],[5,3,1])
        self.assertEqual(c.borrowing_selection,dict(passes=1,budget=9,reserved=7,borrowed=2,recipients=1,unused=0))
        e=c.pruning_trace[0]['local_quota']
        self.assertEqual(e,dict(reserved=dict(a=3,b=3,d=1),borrowed=dict(a=2,b=0,d=0)))
        for p in (a,b,d):
            self.assertTrue(all(n.key==p.root or n.parent in p.nodes for n in p.nodes.values()))

    def test_reserve_contains_local_top_n_on_identical_trees_without_inventing_candidates(self):
        for seed,threshold,fast in product(range(8),(0,.2),(False,True)):
            cfg=ForestConfig(4,prune_nodes=3,min_confidence=threshold,fast_prepare=fast)
            cs=[ForestController(4,(1,2),config=replace(cfg,**opts),loopfill=dict(suffix_budget=0))
                for opts in (dict(allocation='independent'),dict(reserve_local_budget=True))]
            groups=[]
            for c in cs:
                rng=random.Random(seed);group=[]
                for i in range(3):
                    p=c.make_policy(Request(str(i),(1,),30));p.start(2)
                    nodes=[p.nodes[p.root]]
                    for j in range(rng.randrange(14)):
                        parent=rng.choice(nodes);nodes.append(p._new(j+3,parent,rng.choice((0,.1,.5,1.))))
                    group.append(p)
                c.prepare(group);groups.append(group)
            for local,borrow in zip(*groups):
                self.assertLessEqual(set(local.nodes),set(borrow.nodes))
                self.assertTrue(all(n.key==borrow.root or n.parent in borrow.nodes for n in borrow.nodes.values()))
                self.assertTrue(all(score>=threshold for n,_,score in borrow._walk() if n.key!=borrow.root))
            self.assertLessEqual(sum(len(p.nodes)-1 for p in groups[1]),9)

    def test_single_request_matches_independent_selection(self):
        runs=[]
        for opts in (dict(allocation='independent'),*(dict(reserve_local_budget=True,borrow_policy=m)
                     for m in ('all','positive','lagging','lagging_positive'))):
            c=ForestController(4,(1,2),config=ForestConfig(4,prune_nodes=3,**opts),loopfill=dict(indexed=True))
            executor=BoundedOracle(4)
            result=Runtime(executor,1,4).run([Request('a',(1,3,1,3),31)],c.make_policy,batch_policy=c)
            runs.append((result.requests['a'].tokens,result.forwards,executor.batches,c.diagnostics()['work']))
        for r in runs[1:]:self.assertEqual(runs[0],r)

    def test_target_exactness_and_kv_bounds_with_eos_arrivals_and_quiet_windows(self):
        reqs=[Request('a',(1,3,1,3),27),Request('b',(3,4),13,eos_ids=frozenset((9,))),
              Request('c',(5,2,1),18)]
        ref=Runtime(OracleExecutor(prediction),3,3).run(reqs,lambda r:GreedyPipeline(r,32))
        for fast,events,continuous in product((False,True),(False,True),(False,True)):
            configs=[]
            for window in ((1,) if continuous else (1,8)):
                c=ForestController(32,(8,16),config=ForestConfig(4,prune_nodes=3,reserve_local_budget=True,
                    fast_prepare=fast,fast_plan=True,event_accounting=events),loopfill=dict(indexed=True))
                capacity=2 if continuous else 3
                executor=BoundedOracle(capacity*4)
                inputs=[replace(r,arrival_tick=i*37 if continuous else 0) for i,r in enumerate(reqs)]
                result=Runtime(executor,capacity,capacity*4,quiet_window=window).run(inputs,c.make_policy,batch_policy=c,continuous=continuous)
                self.assertEqual({k:r.tokens for k,r in result.requests.items()},{k:r.tokens for k,r in ref.requests.items()})
                self.assertFalse(executor.nodes or executor.prompts)
                for w in c.diagnostics()['work'].values():
                    self.assertEqual(w['outstanding'],0)
                    self.assertEqual(w['executed'],w['committed']+w['discarded'])
                configs.append((executor.batches,c.pruning_trace,c.borrowing_selection,c.diagnostics()['work']))
            if not continuous:self.assertEqual(*configs)

    def test_shared_coda_still_verifies_full_target_prefix(self):
        from test_recurrent_forest_shared_coda import DepthAwareCoda
        from test_recurrent_sglang_huginn import HuginnTimelineTests
        reqs=[Request('a',(2,3),25),Request('b',(1,4),11),Request('c',(5,6),17,arrival_tick=12)]
        outputs=[]
        for opts in (dict(reserve_local_budget=False),*(dict(reserve_local_budget=True,borrow_policy=m)
                     for m in ('all','positive','lagging','lagging_positive'))):
            bridge=DepthAwareCoda(self)
            executor=HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
            c=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,**opts,
                branching='single',share_readout_cache=True),loopfill=dict(suffix_budget=0))
            result=Runtime(executor,2,8).run(reqs,c.make_policy,batch_policy=c,continuous=True)
            outputs.append({k:r.tokens for k,r in result.requests.items()})
            self.assertGreater(bridge.exact_reads,0)
            self.assertFalse(executor.sequences)
            self.assertEqual(sorted(executor.free),list(range(512)))
        for output in outputs[1:]:self.assertEqual(output,outputs[0])

    def test_probe_changes_only_local_quota_flag_and_rejects_unsupported_modes(self):
        from scripts.probe_forest import ARMS, BULK_QUIET_ARMS
        global_arm=ARMS['feedback3r816raw_shared_events_quiet_metadata']
        borrow_arm=ARMS['feedback3r816raw_shared_events_borrow_quiet_metadata']
        self.assertEqual(global_arm[:2],borrow_arm[:2])
        self.assertEqual({k for k in global_arm[2] if global_arm[2][k]!=borrow_arm[2][k]},{'reserve_local_budget'})
        self.assertEqual(BULK_QUIET_ARMS['feedback3r816raw_shared_events_borrow_quiet_metadata'],'metadata')
        base=dict(cells_per_request=4,prune_nodes=3,reserve_local_budget=True)
        for change in (dict(allocation='independent'),dict(budget_scope='capacity'),dict(reserve_root_draft=True),
                       dict(residency_priority='remaining'),dict(prune_nodes=None),dict(reserve_local_budget=1),
                       dict(prune_nodes=0,cells_per_request=1)):
            with self.assertRaises(ValueError):ForestConfig(**(base|change))
        for change in (dict(borrow_policy=True),dict(borrow_policy='unknown'),
                       dict(borrow_policy='lagging',reserve_local_budget=False)):
            with self.assertRaises(ValueError):ForestConfig(**(base|change))
