from types import SimpleNamespace
from unittest import TestCase
import torch

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Request, Runtime
from bench.recurrent.sglang_frontier_state import FrontierStateCache
from test_recurrent_tensor_state_bank import RecordingCoda
import test_recurrent_sglang_huginn as huginn_tests


class FrontierStateTests(TestCase):
    def test_attention_free_injection_mode_keeps_none_on_a_hit(self):
        c=FrontierStateCache();node=SimpleNamespace(hidden=None)
        hidden=torch.randn(1,5)
        self.assertIsNone(c.take([node]));c.store([node],hidden)
        reused=c.take([node]);self.assertIs(reused[0],hidden);self.assertIsNone(reused[1])
        c.store([node],hidden+1);c.clear()
        self.assertEqual(c.work['hit_hidden_rows'],1);self.assertEqual(c.work['hit_injected_rows'],0)

    def test_same_frontier_reuses_exact_tensor_and_flushes_latest_before_reorder_or_pause(self):
        a,b=[SimpleNamespace(slot=i,hidden=torch.tensor([-1.])) for i in (4,5)]
        c=FrontierStateCache();hidden=torch.tensor([[10.],[20.]]);injected=torch.tensor([[1.],[2.]])
        self.assertIsNone(c.take([a,b]));c.store([a,b],hidden,injected)
        reused=c.take([a,b]);self.assertIs(reused[0],hidden);self.assertIs(reused[1],injected)
        c.store([a,b],hidden+1,injected)
        self.assertIsNone(c.take([b,a]))
        self.assertEqual((a.hidden.item(),b.hidden.item()),(11.,21.))
        c.store([b,a],torch.tensor([[30.],[40.]]),injected.flip(0))
        self.assertIsNone(c.take([a]));self.assertEqual((a.hidden.item(),b.hidden.item()),(40.,30.))
        c.store([a],torch.tensor([[50.]]),injected[:1])
        self.assertIsNone(c.take([b]));self.assertEqual((a.hidden.item(),b.hidden.item()),(50.,30.))
        c.store([b],torch.tensor([[60.]]),injected[1:]);c.clear()
        self.assertEqual(b.hidden.item(),60.)
        self.assertEqual(c.work['input_rows'],c.work['hit_hidden_rows']+c.work['materialized_hidden_rows'])
        self.assertFalse(c.states);self.assertIsNone(c.hidden)

    def test_reused_slot_or_identical_value_is_not_node_identity(self):
        c=FrontierStateCache();a=SimpleNamespace(slot=3,hidden=torch.zeros(1))
        c.take([a]);c.store([a],torch.ones(1,1))
        b=SimpleNamespace(slot=3,hidden=torch.zeros(1))
        self.assertIsNone(c.take([b]));self.assertEqual(a.hidden.item(),1.);self.assertEqual(b.hidden.item(),0.)
        c.store([b],torch.full((1,1),2.));c.clear()
        with self.assertRaises(ValueError):c.store([b],torch.ones(1,1))
        c.take([a])
        with self.assertRaises(RuntimeError):c.take([b])
        c.clear()

    def test_all_core_inputs_match_with_branching_pauses_arrivals_and_request_id_reuse(self):
        requests=[Request('a',(2,3,1),23),Request('b',(2,3),9,eos_ids=frozenset((5,))),
                  Request('c',(5,6),17,arrival_tick=11)]
        for policy in ('ar','wfd','loopfill','prune','pause'):
            runs=[]
            for enabled in (False,True):
                bridge=RecordingCoda(self)
                e=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
                e.use_frontier_state_cache(enabled);runtime=Runtime(e,2,34)
                outputs=[]
                for reqs in (requests,[Request('a',(1,6),13)]):
                    controller=None
                    if policy in ('prune','pause'):
                        cfg=(ForestConfig(4,prune_nodes=3,branching='single',share_readout_cache=True)
                             if policy=='prune' else ForestConfig(2))
                        controller=ForestController(8,(2,4),config=cfg,loopfill=dict(indexed=True))
                        factory=controller.make_policy
                    elif policy=='loopfill':factory=lambda r:LoopFill(r,8,(2,4),nodes=16,indexed=True)
                    else:factory=lambda r:GreedyPipeline(r,8,() if policy=='ar' else (2,))
                    result=runtime.run(reqs,factory,batch_policy=controller,continuous=True)
                    outputs.append({k:r.tokens for k,r in result.requests.items()})
                    self.assertFalse(e.sequences);self.assertEqual(sorted(e.free),list(range(512)))
                    if enabled:self.assertFalse(e._frontier_states.states)
                    if policy=='pause':self.assertGreater(controller.diagnostics()['paused_node_steps'],0)
                runs.append((bridge.inputs,outputs,e.frontier_state_snapshot()))
            self.assertEqual(runs[0][1],runs[1][1]);self.assertEqual(len(runs[0][0]),len(runs[1][0]))
            for x,y in zip(runs[0][0],runs[1][0],strict=True):
                self.assertEqual(x[0],y[0]);self.assertTrue(torch.equal(x[1],y[1]));self.assertTrue(torch.equal(x[2],y[2]))
            stats=runs[1][2];rows=sum(len(x[0]) for x in runs[1][0])
            self.assertEqual(stats['lookups'],len(runs[1][0]));self.assertEqual(stats['input_rows'],rows)
            self.assertEqual(stats['input_rows'],stats['stored_rows'])
            self.assertEqual(stats['materialized_hidden_rows']+stats['hit_hidden_rows'],rows)
            self.assertEqual(stats['flushes']+stats['hits'],stats['stores'])
            self.assertGreater(stats['hits'],0)

    def test_cache_switch_is_idle_only_and_excludes_explicit_state_copies(self):
        e=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),RecordingCoda(self))
        e.use_frontier_state_cache(True)
        with self.assertRaises(ValueError):e.use_tensor_state_bank(True)
        e.use_frontier_state_cache(False);e.use_tensor_state_bank(True)
        with self.assertRaises(ValueError):e.use_frontier_state_cache(True)
        e.use_tensor_state_bank(False);e.sequences['open']=object()
        with self.assertRaises(ValueError):e.use_frontier_state_cache(True)
