from dataclasses import replace
from unittest import TestCase

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline
from bench.recurrent.runtime import Lane, Readout, Request, Runtime
from test_recurrent_forest_suffix_gate import prediction
from test_recurrent_runtime import OracleExecutor


class AccountingController(ForestController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accounting_trace = []

    def make_policy(self, request):
        policy = super().make_policy(request)
        original = policy.step

        def step(lanes, readouts):
            retention = original(lanes, readouts)
            work = policy.work()
            assert work['executed'] == work['committed'] + work['discarded'] + work['outstanding']
            self.accounting_trace.append((request.request_id, work, dict(policy.suffix_counts)))
            return retention
        policy.step = step
        return policy


class EventAccountingTests(TestCase):
    def test_all_lanes_outputs_sources_and_intermediate_work_match_legacy(self):
        requests = [Request('a',(1,2,3,4,1,2),27),Request('b',(3,4,1),17,eos_ids=frozenset((4,))),
                    Request('c',(2,3,4,1),23,arrival_tick=29)]
        configs = [ForestConfig(2, priority='remaining'), ForestConfig(1,prune_nodes=0),
                   ForestConfig(4,prune_nodes=3), ForestConfig(4,prune_nodes=3,allocation='independent'),
                   ForestConfig(4,prune_nodes=3,budget_scope='capacity'),
                   ForestConfig(4,prune_nodes=3,reserve_root_draft=True),
                   ForestConfig(4,prune_nodes=3,residency_priority='remaining'),
                   ForestConfig(4,prune_nodes=3,branching='single',skip_feedback_confidence=.8),
                   ForestConfig(4,prune_nodes=3,branching='single',suffix_trigger='draft',suffix_confidence=.7)]
        for depth, depths in ((4,(1,2)), (32,(8,16))):
            expected=Runtime(OracleExecutor(prediction),3,3).run(
                [replace(r,arrival_tick=0) for r in requests],lambda r:GreedyPipeline(r,depth))
            for cfg in configs:
                for suffix in (0,4):
                    with self.subTest(depth=depth,cfg=cfg,suffix=suffix):
                        runs=[]
                        for events in (False,True):
                            c=AccountingController(depth,depths,config=replace(cfg,event_accounting=events),
                                batch_capacity=2,loopfill=dict(indexed=True,suffix_budget=suffix,audit_emissions=True))
                            executor=OracleExecutor(prediction)
                            result=Runtime(executor,2,34).run(requests,c.make_policy,batch_policy=c,continuous=True)
                            self.assertEqual({k:r.tokens for k,r in result.requests.items()},
                                             {k:r.tokens for k,r in expected.requests.items()})
                            self.assertFalse(executor.nodes or executor.prompts)
                            d=c.diagnostics();d.pop('config');d.pop('planning_seconds');d['pruning'].pop('seconds')
                            runs.append((executor.batches,executor.commits,executor.discarded,
                                         c.accounting_trace,d,{k:p.emissions for k,p in c.trees.items()}))
                        self.assertEqual(runs[0],runs[1])

    def test_multiple_full_depth_commits_in_one_forward_count_once(self):
        for events in (False,True):
            c=ForestController(4,(1,2),config=ForestConfig(4,prune_nodes=3,event_accounting=events),
                loopfill=dict(suffix_budget=4))
            p=c.make_policy(Request('a',(1,),3));p.start(2)
            root=p.nodes[p.root];child=p._new(3,root,.9,origin=('suffix',None,None))
            root.completed=child.completed=3
            p.executed_cells=6;p.suffix_counts['executed']=3
            lanes=tuple(Lane(n.key,n.parent,n.position,n.token,3,'target',1) for n in (root,child))
            delta=p.step(lanes,{root.key:Readout(3),child.key:Readout(4)})
            self.assertEqual(delta.verified,(root.key,child.key))
            self.assertEqual(p.work(),dict(executed=8,committed=8,discarded=0,outstanding=0))
            self.assertEqual((p.suffix_counts['executed'],p.suffix_counts['committed']), (4,4))
            self.assertIsNone(p._accounted_commit)

    def test_outside_step_pruning_and_tail_eviction_include_computed_work(self):
        for events in (False,True):
            c=ForestController(4,(1,2),config=ForestConfig(4,prune_nodes=3,event_accounting=events),
                loopfill=dict(suffix_budget=4))
            p=c.make_policy(Request('a',(1,),3));p.start(2)
            root=p.nodes[p.root];child=p._new(3,root,.9,origin=('suffix',None,None))
            root.completed=3;child.completed=2;p.executed_cells=5;p.suffix_counts['executed']=2
            p.keep({root.key})
            self.assertEqual(p.work(),dict(executed=5,committed=0,discarded=2,outstanding=3))
            self.assertEqual(p.suffix_counts['discarded'],2)
            p.step((Lane(root.key,root.parent,root.position,root.token,3,'target',1),),{root.key:Readout(7)})
            self.assertEqual(p.work(),dict(executed=6,committed=4,discarded=2,outstanding=0))

    def test_mode_requires_explicit_boolean(self):
        for value in (1,'yes',None):
            with self.assertRaises(ValueError):ForestConfig(event_accounting=value)
