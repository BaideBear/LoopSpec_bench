from types import SimpleNamespace
from unittest import TestCase
import torch

from bench.recurrent.forest import ForestConfig, ForestController
from bench.recurrent.policies import GreedyPipeline, LoopFill
from bench.recurrent.runtime import Readout, Request, Runtime
from bench.recurrent.sglang_ouro import SGLangOuroExecutor
from bench.recurrent.sglang_state_bank import TensorStateBank
from test_recurrent_forest_shared_coda import DepthAwareCoda
import test_recurrent_sglang_huginn as huginn_tests


class RecordingCoda(DepthAwareCoda):
    def __init__(self,test):
        super().__init__(test);self.inputs=[]

    def core_lanes(self,lanes,rows,hidden,injected):
        self.inputs.append((tuple(lanes),hidden.clone(),injected.clone()))
        return super().core_lanes(lanes,rows,hidden,injected)


class TensorStateBankTests(TestCase):
    def test_arbitrary_slots_preserve_bits_and_can_be_reused(self):
        for dtype in (torch.float32,torch.bfloat16):
            bank=TensorStateBank(8);ids=torch.tensor([7,1,4]);values=torch.randn(3,5).to(dtype)
            bank.write('hidden',ids,values)
            self.assertTrue(torch.equal(bank.gather('hidden',ids.flip(0)),values.flip(0)))
            replacement=values+1;bank.write('hidden',ids,replacement)
            self.assertTrue(torch.equal(bank.gather('hidden',ids),replacement))
            self.assertEqual(bank.allocated_bytes,8*5*values.element_size())
            with self.assertRaises(ValueError):bank.write('hidden',ids,torch.zeros(3,6,dtype=dtype))

    def test_huginn_full_core_inputs_are_bitwise_identical_after_pruning_arrivals_and_slot_reuse(self):
        reqs=[Request('a',(2,3,1),23),Request('b',(2,3),9,eos_ids=frozenset((5,))),
              Request('c',(5,6),17,arrival_tick=11)]
        for policy in ('ar','wfd','loopfill','forest'):
            runs=[]
            for enabled in (False,True):
                bridge=RecordingCoda(self)
                executor=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),bridge)
                executor.use_tensor_state_bank(enabled)
                runtime=Runtime(executor,2,34)
                for requests in (reqs,[Request('later',(1,6),13)]):
                    controller=None
                    if policy=='forest':
                        controller=ForestController(8,(2,4),config=ForestConfig(4,prune_nodes=3,
                            branching='single',share_readout_cache=True,reserve_root_draft=True),
                            loopfill=dict(suffix_budget=0))
                        factory=controller.make_policy
                    elif policy=='loopfill':factory=lambda r:LoopFill(r,8,(2,4),nodes=16,indexed=True)
                    else:factory=lambda r:GreedyPipeline(r,8,() if policy=='ar' else (2,))
                    result=runtime.run(requests,factory,batch_policy=controller,continuous=True)
                    self.assertFalse(executor.sequences)
                    self.assertEqual(sorted(executor.free),list(range(512)))
                runs.append((bridge.inputs,result.requests,executor.tensor_state_snapshot()))
            self.assertEqual(runs[0][1].keys(),runs[1][1].keys())
            self.assertEqual([r.tokens for r in runs[0][1].values()],[r.tokens for r in runs[1][1].values()])
            self.assertEqual(len(runs[0][0]),len(runs[1][0]))
            for a,b in zip(runs[0][0],runs[1][0],strict=True):
                self.assertEqual(a[0],b[0]);self.assertTrue(torch.equal(a[1],b[1]));self.assertTrue(torch.equal(a[2],b[2]))
            work=runs[1][2];rows=sum(len(x[0]) for x in runs[1][0])
            self.assertEqual(work['hidden_rows_gathered'],rows)
            self.assertEqual(work['injected_rows_gathered'],rows)
            self.assertEqual(work['hidden_rows_stored']-rows,work['injected_rows_stored'])

    def test_ouro_uses_same_embeddings_core_inputs_and_results(self):
        reqs=[Request('a',(1,2),18),Request('b',(4,5),11)]
        runs=[]
        for mode in ('off','bank','frontier'):
            e=object.__new__(SGLangOuroExecutor);e.device=torch.device('cpu');e.depth=4;e.capacity=128
            e.sequences={};e._partial_prefills={};e.free=list(range(127,-1,-1));e._slot_ids=list(range(512))
            e.audit=e.pass_timer=None;e.make_state=SimpleNamespace
            e.model=SimpleNamespace(pre_executor=SimpleNamespace(embed_tokens=lambda ids:ids[:,None].float()))
            inputs=[]
            def core(lanes,rows,hidden):
                inputs.append((tuple(lanes),hidden.clone()))
                return SimpleNamespace(hidden=hidden+10)
            e.bridge=SimpleNamespace(core_lanes=core,post_only=lambda tokens,positions:SimpleNamespace(positions=positions),
                readout=lambda state,post:torch.nn.functional.one_hot(((state.hidden[:,0].long()+1)%10),10).float()*12)
            def prefill(batch):
                e._open_prompts(batch)
                return {p.request.request_id:Readout((p.request.prompt[-1]+1)%10) for p in batch}
            e.prefill=prefill;e.use_tensor_state_bank(mode=='bank');e.use_frontier_state_cache(mode=='frontier')
            result=Runtime(e,2,8).run(reqs,lambda r:GreedyPipeline(r,4,(1,2)))
            self.assertFalse(e.sequences);self.assertEqual(sorted(e.free),list(range(128)))
            if mode=='frontier':
                work=e.frontier_state_snapshot()
                # R1/R2 can change this short-depth frontier on every pass.
                self.assertEqual(work['lookups'],result.forwards)
                self.assertEqual(work['hit_injected_rows'],0)
                self.assertEqual(work['hit_hidden_rows']+work['materialized_hidden_rows'],
                                 sum(len(row[0]) for row in inputs))
            runs.append((inputs,result,e.tensor_state_snapshot()))
        for actual in runs[1:]:
            self.assertEqual(len(runs[0][0]),len(actual[0]))
            for a,b in zip(runs[0][0],actual[0],strict=True):
                self.assertEqual(a[0],b[0]);self.assertTrue(torch.equal(a[1],b[1]))
            self.assertEqual({k:r.tokens for k,r in runs[0][1].requests.items()},
                             {k:r.tokens for k,r in actual[1].requests.items()})
        self.assertEqual(runs[1][2]['injected_rows_gathered'],0)

    def test_storage_cannot_change_while_requests_are_open(self):
        e=huginn_tests.HuginnTimelineTests.executor(8,512,(2,4,8),RecordingCoda(self))
        e.use_tensor_state_bank(True);e.sequences['open']=object()
        with self.assertRaises(ValueError):e.use_tensor_state_bank(False)
        e.sequences.clear();e.use_tensor_state_bank(False)
        self.assertFalse(e.tensor_state_snapshot()['enabled'])
