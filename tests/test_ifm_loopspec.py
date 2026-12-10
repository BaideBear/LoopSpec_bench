"""Exercise real IFM layers on a tiny random model; no acceptance claims."""
import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'IFM CUDA integration test')
class IfmAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bench.ifm_native import install
        install()
        from xllm.config import ModelConf
        from xllm.models.looped import Huginn
        from bench.ifm_loopspec import IfmLoopModel
        torch.manual_seed(991)
        config=ModelConf.from_dict(dict(arch='huginn',model_dim=128,num_heads=2,num_kv_heads=1,head_dim=64,
            rope_head_dim=64,num_layers=3,ffn_hidden_dim=256,vocab_size=32,num_experts=25,
            num_activated_experts=2,expert_inter_dim=128,moe_expert_backend='sequential',
            moe_permutation_backend='torch',apply_rmsnorm=True,norm_affine=True,rmsnorm_eps=1e-6,
            causal_attn_backend='flash',fused_block=False,fused_output_layer=False,loop_times=8,
            huginn_prelude_layers=1,huginn_recurrent_layers=1,huginn_coda_layers=1,
            huginn_state_init='normal',huginn_input_injection='diagonal',init_mode='gaussian',init_std=0.02,
            dropout=0.,hidden_dropout=0.,attention_dropout=0.,swiglu=True,scale_emb=False))
        tokenizer=SimpleNamespace(bos_id=0,eos_id=1,pad_id=-1)
        with torch.device('cuda'):
            cls.model=Huginn(config,tokenizer).to(dtype=torch.bfloat16).eval()
        cls.adapter=IfmLoopModel(cls.model,tokenizer,config)
        cls.config=config
        cls.tokenizer=tokenizer

    @torch.inference_mode() if torch else lambda fn:fn
    def test_prefill_is_native(self):
        ids=[0,5,8,3]
        reference,aux,cache=self.model(torch.tensor([ids],device='cuda'),multi_segments=False)
        actual=self.adapter.prefill(ids)[8]
        self.assertTrue(torch.equal(reference[0,-1],actual))

    @torch.inference_mode() if torch else lambda fn:fn
    def test_pipeline_matches_ar_and_counts(self):
        ids=[0,7,9]
        expected,_=self.adapter.ar(ids,12)
        for first,second in ((1,None),(2,None),(4,None),(1,4)):
            actual,executor=self.adapter.speculate(ids,12,first,second)
            self.assertEqual(actual,expected)
            self.assertEqual(executor.counts['final_verifications'],11)
            self.assertEqual(executor.counts['x1_accepted']+executor.counts['x1_rejected'],11)
            self.assertEqual(len(executor.events),11)

    @torch.inference_mode() if torch else lambda fn:fn
    def test_absolute_initial_state(self):
        state=self.model.initialize_recurrent_state(torch.zeros(1,10,128,device='cuda',dtype=torch.bfloat16))
        for pos in (0,3,9):
            row=self.model.initialize_recurrent_state(torch.zeros(1,1,128,device='cuda',dtype=torch.bfloat16),cache_len=pos)
            self.assertTrue(torch.equal(row,state[:,pos:pos+1]))

    @torch.inference_mode() if torch else lambda fn:fn
    def test_sibling_kv_isolation(self):
        ids=[0,5,2]
        self.adapter.prefill(ids)
        parent=self.adapter.initialize(4,3,None)
        self.adapter.recur(parent,0)
        saved={key:(k.clone(),v.clone(),length) for key,(k,v,length) in parent.cache.items()}
        a=self.adapter.initialize(8,4,parent)
        b=self.adapter.initialize(9,4,parent)
        self.adapter.recur(a,0);self.adapter.recur(b,0)
        for key,(k,v,length) in saved.items():
            pk,pv,pl=parent.cache[key]
            self.assertTrue(torch.equal(k,pk) and torch.equal(v,pv))
            self.assertEqual(length,pl)
            ak,av,al=a.cache[key];bk,bv,bl=b.cache[key]
            self.assertTrue(torch.equal(ak[:,:length],k) and torch.equal(bk[:,:length],k))
            self.assertNotEqual(ak.data_ptr(),bk.data_ptr())

    @torch.inference_mode() if torch else lambda fn:fn
    def test_fp32_cached_matches_native_prefix(self):
        previous=torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32=False
            self.model.to(dtype=torch.float32)
            ids=[0,5,2,9]
            target,events=self.adapter.ar(ids,4)
            for i in range(4):
                native,_,_=self.model(torch.tensor([ids+target[:i]],device='cuda'),multi_segments=False)
                torch.testing.assert_close(events[i]['logits'],native[0,-1].cpu(),rtol=1e-4,atol=1e-5)
        finally:
            self.model.to(dtype=torch.bfloat16)
            torch.backends.cuda.matmul.allow_tf32=previous

    @torch.inference_mode() if torch else lambda fn:fn
    def test_native_topologies_and_pipeline(self):
        import copy
        from xllm.models.looped import Huginn,LoopedTransformer
        from bench.ifm_loopspec import IfmLoopModel
        for variant in ('ouro','middle','middle_injection'):
            with self.subTest(variant=variant):
                cfg=copy.deepcopy(self.config)
                cfg.arch='transformer' if variant=='ouro' else 'huginn'
                cfg.loop_times=4 if variant=='ouro' else 8
                cfg.loop_start_layer=0;cfg.loop_end_layers=3
                cfg.huginn_state_init='input'
                cfg.huginn_input_injection='diagonal' if variant=='middle_injection' else 'none'
                with torch.device('cuda'):
                    model=(LoopedTransformer if variant=='ouro' else Huginn)(cfg,self.tokenizer).to(dtype=torch.bfloat16).eval()
                adapter=IfmLoopModel(model,self.tokenizer,cfg)
                ids=[0,5,2,9]
                native,_,_=model(torch.tensor([ids],device='cuda'),multi_segments=False)
                self.assertTrue(torch.equal(native[0,-1],adapter.prefill(ids)[cfg.loop_times]))
                expected,_=adapter.ar(ids,10)
                quarter,half=cfg.loop_times//4,cfg.loop_times//2
                for first,second in ((quarter,None),(half,None),(quarter,half)):
                    actual,executor=adapter.speculate(ids,10,first,second)
                    self.assertEqual(actual,expected)
                    self.assertEqual(executor.counts['final_verifications'],9)
                    self.assertEqual(executor.counts['started_branches'],executor.counts['discarded_branches'])

    @torch.inference_mode() if torch else lambda fn:fn
    def test_arbitrary_deeper_readouts_reuse_native_pipeline(self):
        from bench.deep_draft import speculate,ReadoutSchedule
        ids=[0,7,9]
        expected,_=self.adapter.ar(ids,15)
        for first,second in ((2,None),(4,None),(6,None),(2,4),(4,6)):
            actual,executor=speculate(self.adapter,ids,15,first,second)
            self.assertEqual(actual,expected)
            self.assertEqual(executor.counts['final_verifications'],14)
            self.assertEqual(executor.counts['started_branches'],executor.counts['discarded_branches'])
        for first,second in ((1,None),(2,None),(4,None),(1,4)):
            original,old=self.adapter.speculate(ids,15,first,second)
            actual,new=speculate(self.adapter,ids,15,first,second)
            self.assertEqual(actual,original)
            self.assertEqual(old.events,new.events)
        with self.assertRaises(ValueError):ReadoutSchedule(8,4,8)


if __name__=='__main__':unittest.main()
