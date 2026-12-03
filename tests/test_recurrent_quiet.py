from dataclasses import replace
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Lane, Request, Runtime
from bench.recurrent.wavefront import WaveFront
from test_recurrent_forest_suffix_gate import prediction
from test_recurrent_runtime import OracleExecutor


def work(result):
    return ({k:(r.tokens,r.stop,r.loop_steps,r.loop_rows) for k,r in result.requests.items()},
            result.forwards,result.mixed_forwards,result.max_width,result.max_forward_requests)


class QuietTests(TestCase):
    requests = [Request('a',(1,2,3,4,1,2),27), Request('b',(3,4,1),17,eos_ids=frozenset((4,))),
                Request('c',(2,3,4,1),23)]

    def compare(self, factory, *, rows=64, controller=None):
        runs=[]
        for window in (1,8):
            executor=OracleExecutor(prediction)
            c=controller() if controller else None
            result=Runtime(executor,3,rows,quiet_window=window).run(
                self.requests,c.make_policy if c else factory,batch_policy=c)
            self.assertFalse(executor.nodes or executor.prompts)
            self.assertEqual(result.forwards,result.scheduler_steps+result.coalesced_forwards)
            d=c.diagnostics() if c else None
            if d:
                d.pop('planning_seconds');d['pruning'].pop('seconds')
            runs.append((work(result),executor.batches,[t for t in executor.commits if t],
                         executor.discarded,d,{k:p.emissions for k,p in c.trees.items()} if c else None))
            if window==8:compressed=result.coalesced_forwards
        self.assertEqual(runs[0],runs[1])
        return compressed

    def test_ar_wavefront_and_loopfill_preserve_every_executed_lane_and_commit(self):
        for depth,drafts in ((4,(1,2)),(32,(8,16)),(11,(3,7))):
            factories=[lambda r:GreedyPipeline(r,depth), lambda r:WaveFront(r,depth,drafts[0]),
                       lambda r:LoopFill(r,depth,drafts,suffix_budget=4,indexed=True,audit_emissions=True)]
            for make in factories:
                with self.subTest(depth=depth,make=make):
                    skipped=self.compare(make)
                    if depth==32:self.assertGreater(skipped,0)

    def test_forest_preserves_all_work_feedback_and_sampled_pruning_trace(self):
        for allocation,events,suffix,conditional in product(('global','independent'),(False,True),(0,4),(False,True)):
            cfg=ForestConfig(4,prune_nodes=3,fast_prepare=True,fast_plan=True,allocation=allocation,
                event_accounting=events,branching='single' if conditional else 'all',
                skip_feedback_confidence=.8 if conditional else None,feedback_decay=.5)
            with self.subTest(cfg=cfg,suffix=suffix):
                skipped=self.compare(None,controller=lambda:ForestController(32,(8,16),config=cfg,
                    loopfill=dict(suffix_budget=suffix,indexed=True,audit_emissions=True)))
                self.assertGreater(skipped,0)

    def test_unsupported_budget_modes_keep_single_step_scheduling(self):
        for cfg in (ForestConfig(2),ForestConfig(4,prune_nodes=3),
                    ForestConfig(4,prune_nodes=3,fast_prepare=True,min_confidence=.01),
                    ForestConfig(4,prune_nodes=3,fast_prepare=True,budget_scope='capacity'),
                    ForestConfig(4,prune_nodes=3,fast_prepare=True,residency_priority='remaining')):
            with self.subTest(cfg=cfg):
                self.assertEqual(self.compare(None,controller=lambda:ForestController(32,(8,16),config=cfg,
                    batch_capacity=3,loopfill=dict(suffix_budget=0))),0)

    def test_partial_admission_preserves_fairness(self):
        self.compare(lambda r:GreedyPipeline(r,32),rows=2)

    def test_direct_frames_preserve_tree_layout_without_generic_dataclass_copy(self):
        with patch('bench.recurrent.runtime.replace',side_effect=AssertionError('unexpected lane copy')):
            self.assertGreater(self.compare(lambda r:WaveFront(r,32,8)),0)
            for layout in ('split','tree'):
                self.assertGreater(self.compare(None,controller=lambda:ForestController(32,(8,16),
                    config=ForestConfig(4,prune_nodes=3,fast_prepare=True,layout=layout),
                    loopfill=dict(suffix_budget=0))),0)

    def test_continuous_and_chunked_modes_reject_quiet_opt_in(self):
        for kwargs in (dict(continuous=True),dict(prefill_chunk_tokens=2)):
            with self.assertRaisesRegex(ValueError,'fixed-batch'):
                Runtime(OracleExecutor(),3,32,quiet_window=8).run(
                    self.requests,lambda r:GreedyPipeline(r,32),**kwargs)
        for n in (0,-1,True,1.5):
            with self.assertRaises(ValueError):Runtime(OracleExecutor(),3,32,quiet_window=n)

    def test_refuses_to_cross_even_a_skipped_readout_checkpoint(self):
        c=ForestController(32,(8,16),config=ForestConfig(4,prune_nodes=3,branching='single',
                           skip_feedback_confidence=.8),loopfill=dict(suffix_budget=0))
        p=c.make_policy(self.requests[0]);p.start(2)
        n=p.nodes[p.root];n.completed=14
        lanes=(Lane(n.key,None,n.position,n.token,14),)
        self.assertEqual(p.quiet_horizon(lanes,8),1)
        with self.assertRaises(ValueError):p.step_quiet(lanes,2)
        self.assertEqual(n.completed,14)

    def test_native_coda_slots_and_target_prefixes_match_single_loop_execution(self):
        from test_recurrent_forest_shared_coda import DepthAwareCoda
        from test_recurrent_sglang_huginn import HuginnTimelineTests
        runs=[]
        for window in (1,8):
            bridge=DepthAwareCoda(self,target=32)
            executor=HuginnTimelineTests.executor(32,1024,(8,16,32),bridge)
            c=ForestController(32,(8,16),config=ForestConfig(4,prune_nodes=3,fast_prepare=True,
                event_accounting=True,share_readout_cache=True),
                loopfill=dict(suffix_budget=2,indexed=True))
            result=Runtime(executor,3,12,quiet_window=window).run(self.requests,c.make_policy,batch_policy=c)
            runs.append((work(result),bridge.exact_reads,bridge.wrong_drafts,c.diagnostics()['work']))
            self.assertFalse(executor.sequences or executor.request_coda_groups)
            self.assertEqual(sorted(executor.free),list(range(1024)))
            if window==8:self.assertGreater(result.coalesced_forwards,0)
        self.assertEqual(runs[0],runs[1])
