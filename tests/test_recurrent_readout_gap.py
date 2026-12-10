"""Gap scores are a new ranking rule; native target selection stays exact."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from bench.recurrent.benchmark import run_arm
from bench.recurrent.ouro import OuroExecutor,_readout_batch
from bench.recurrent.readout_gap import RelativeGapTop2,relative_gap_readout
from bench.recurrent.runtime import Lane,Request,Runtime
from bench.recurrent.sampling import PositionSampling
from scripts.plan_forest_mixed64 import arm_specs
from scripts.probe_forest import ARMS,probe_depths,readout_arm_runs
from test_recurrent_ouro import tiny_ouro,dense_recurrent
from test_recurrent_runtime import OracleExecutor
from test_recurrent_forest import prediction


class RelativeGapTests(TestCase):
    def test_native_argmax_second_max_and_relative_scores_with_strides_ties_and_extremes(self):
        for dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
            raw=torch.tensor([[2,1,0,-200,-201],[0,0,0,0,0],[60000,-60000,0,1,2],
                              [-float('inf'),-float('inf'),-float('inf'),-float('inf'),-float('inf')]],dtype=dtype)
            storage=torch.empty((4,10),dtype=dtype);storage[:,::2]=raw
            logits=storage[:,::2];indices=torch.tensor([3,0,2,1]);choices=logits.argmax(-1,keepdim=True)[indices]
            adapter=RelativeGapTop2()
            with patch.object(torch.Tensor,'softmax',side_effect=AssertionError('No complete-vocabulary softmax')):
                ids,scores=adapter(logits,indices,choices)
            self.assertTrue(torch.equal(ids[:,:1],choices));self.assertTrue(torch.all(ids[:,0]!=ids[:,1]))
            selected=logits[indices].float();masked=selected.clone().scatter_(1,choices,-float('inf'))
            self.assertTrue(torch.equal(selected.gather(1,ids[:,1:]),masked.max(-1,keepdim=True).values))
            self.assertTrue(torch.all(scores[:,0]>=scores[:,1]));self.assertTrue(torch.isfinite(scores).all())
            self.assertTrue(torch.equal(scores.sum(-1),torch.ones(4)))
            self.assertEqual(scores.dtype,torch.float32);self.assertEqual((adapter.calls,adapter.rows),(1,4))
        # Deliberately different from globally normalized probabilities.
        x=torch.tensor([[2.,1.,0.]]);ids,s=RelativeGapTop2()(x,torch.tensor([0]),x.argmax(-1,keepdim=True))
        self.assertFalse(torch.allclose(s,x.softmax(-1).gather(1,ids)))

    def test_mixed_readout_targets_gains_and_legacy_two_argument_callback_are_unchanged(self):
        x=torch.tensor([[2.,1.,0.],[0.,4.,2.],[0.,0.,0.]])
        lanes=[Lane(('a',0),None,0,1,0,'draft',2,compare_token=1),
               Lane(('b',0),None,0,1,3,'target'),Lane(('c',0),None,0,1,1,'draft',2)]
        native=_readout_batch(x,lanes)
        gap=_readout_batch(x,lanes,draft_top2=RelativeGapTop2())
        for key in native:self.assertEqual(gap[key].token,native[key].token)
        self.assertEqual(gap[('a',0)].advantage,native[('a',0)].advantage)
        self.assertEqual(gap[('b',0)],native[('b',0)])
        self.assertTrue(all(gap[l.key].top[0][0]==gap[l.key].token for l in (lanes[0],lanes[2])))
        calls=[]
        def legacy(logits,indices):
            calls.append(indices.tolist());values,ids=logits.index_select(0,indices).float().softmax(-1).topk(2,-1)
            return ids,values
        self.assertEqual(_readout_batch(x,lanes,draft_top2=legacy),native)
        self.assertEqual(calls,[[0,2]])

    def test_callback_is_restored_even_when_an_arm_fails(self):
        for present in (False,True):
            old=object();executor=SimpleNamespace()
            if present:executor.draft_top2=old
            with self.assertRaisesRegex(RuntimeError,'intentional'):
                with relative_gap_readout(executor):
                    self.assertIsInstance(executor.draft_top2,RelativeGapTop2)
                    raise RuntimeError('intentional')
            self.assertEqual(hasattr(executor,'draft_top2'),present)
            if present:self.assertIs(executor.draft_top2,old)

    def test_actual_tensor_kv_and_ties_match_dense_full_target_without_callback_leakage(self):
        previous=torch.get_num_threads();torch.set_num_threads(1);self.addCleanup(torch.set_num_threads,previous)
        _,options,config=ARMS['gap_joint16_ouro']
        requests=[Request('a',(1,4,1,4),12),Request('b',(8,2),9)]
        for ties in (False,True):
            model=tiny_ouro()
            if ties:
                with torch.no_grad():model.lm_head.weight.zero_()
            expected={}
            with torch.inference_mode():
                for r in requests:
                    tokens=[]
                    for _ in range(r.max_new_tokens):
                        hidden,_=dense_recurrent(model,r.prompt+tuple(tokens),4)
                        tokens.append(int(model.lm_head(hidden[-1][-1]).argmax()))
                    expected[r.request_id]=tuple(tokens)
                executor=OuroExecutor(model,4,capacity=240)
                result,diagnostics=run_arm(Runtime(executor,2,98),requests,'forest_gap',1,forest=config,loopfill=options)
                self.assertEqual({k:v.tokens for k,v in result.requests.items()},expected)
                self.assertGreater(diagnostics['relative_gap_readout']['calls'],0)
                self.assertFalse(diagnostics['relative_gap_readout']['full_vocabulary_probability'])
                self.assertFalse(hasattr(executor,'draft_top2'));self.assertFalse(executor.sequences)
                self.assertEqual(sorted(executor.free),list(range(240)))

    def test_research_scope_rejects_fake_adapter_execution_sampling_and_formal_promotion(self):
        _,options,cfg=ARMS['gap_joint16_ouro'];request=Request('a',(1,2),8)
        runtime=Runtime(OracleExecutor(prediction),1,49)
        with self.assertRaisesRegex(ValueError,'did not exercise'):
            run_arm(runtime,[request],'forest_gap',1,forest=cfg,loopfill=options)
        self.assertFalse(hasattr(runtime.executor,'draft_top2'))
        with self.assertRaisesRegex(ValueError,'greedy'):
            run_arm(runtime,[replace(request,sampling=PositionSampling(.7,42,'test'))],'forest_gap',1,forest=cfg,loopfill=options)
        for model,label,depth in (('ouro-1.4b','gap_joint16_ouro',1),('huginn-3.5b','gap_middle12_quiet_metadata',8)):
            with self.assertRaises(ValueError):arm_specs(model,depth,label)
            with self.assertRaises(ValueError):readout_arm_runs([label],True)
            self.assertEqual(readout_arm_runs([label],False),[(label,'legacy',label)])
        self.assertEqual(probe_depths('ouro-1.4b',['gap_joint16_ouro']),(4,(1,2,3)))
