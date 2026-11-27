"""Trace LoopCache final full-depth decisions and control GEMM row shapes."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json
from scripts.diagnose_huginn_wfd_logits import describe


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['native','linear'],required=True);p.add_argument('--sample',default='gsm8k:0');args=p.parse_args()
    import torch
    from bench.worker import LoopCacheRuntime
    job=read_json(ROOT/'configs/latency_huginn.json')
    job.update(model='huginn-3.5b',method='loopcache',batch_size=1,mode='greedy',draft_depth=8,max_context_tokens=2048,measure_latency=False)
    runtime=LoopCacheRuntime(job,ROOT/'models/Huginn-3.5B');model=runtime.model
    import loopcache.batching as batching
    from loopcache.batching.attention import indexed_batch_attention
    source=ROOT/'results/huginn_native_ar_20261126/loopcache/ar_records.jsonl'
    record=next(json.loads(s) for s in source.read_text().splitlines() if json.loads(s)['sample_id']==args.sample)
    ids=record['input_ids'];length=len(ids)
    out=ROOT/'results/huginn_operator_diagnosis_20261127/loopcache'/args.mode
    out.mkdir(parents=True,exist_ok=True)
    original_linear=torch.nn.Linear.forward
    def linear(self,x):
        n=x.numel()//x.shape[-1]
        if model._batch_engine is not None and n>1:
            return torch.cat([original_linear(self,row.reshape(1,1,-1)) for row in x.reshape(-1,x.shape[-1])],dim=1).reshape(*x.shape[:-1],self.out_features)
        return original_linear(self,x)
    baseline_logits=[]
    with torch.inference_mode(),patch.object(torch.nn.Linear,'forward',linear if args.mode=='linear' else original_linear):
        with model.attention_context():prepared=model.prepare_batch([ids],128,job['seed'],256)
        baseline_logits.append(prepared.logits[0].float().cpu())
        current=int(prepared.logits.argmax());tokens=[current]
        model._batch_engine=SimpleNamespace(attention=lambda q,k,v,cache,slots,positions,valid:indexed_batch_attention(model,q,k,v,cache,slots,positions,valid))
        try:
            for index in range(127):
                positions=torch.tensor([[length+index]],device=model.device);valid=torch.ones_like(positions,dtype=torch.bool)
                hidden,injected=model.initialize_rows(torch.tensor([[current]],device=model.device),positions,prepared.cache,valid)
                for depth in range(32):hidden=model.advance_rows(hidden,injected,positions,depth,prepared.cache,valid)
                hidden=model.finish_rows(hidden,positions,prepared.cache,valid)
                logits=model.model.lm_head(hidden)[0,0];baseline_logits.append(logits.float().cpu())
                current=int(logits.argmax());tokens.append(current)
        finally:model._batch_engine=None
        assert tokens==record['token_ids'][0], 'AR trace changed output'
        original_capture=batching.capture
        cases=[]
        for depth in (8,16):
            runtime.job['draft_depth']=depth
            captured=[]
            holder={}
            def lm_hook(module,inputs,output):
                if model._batch_engine is not None:holder['logits']=output
            handle=model.model.lm_head.register_forward_hook(lm_hook)
            class TracedGraph:
                def __init__(self,graph,decoder):self.graph,self.decoder=graph,decoder
                def replay(self):
                    decoder=self.decoder
                    final=bool(decoder.valid[0,0]) and int(decoder.depths[0,0])==31
                    index=int(decoder.count[0])
                    self.graph.replay()
                    if final:
                        logits=holder['logits'][0,0].detach().float().cpu()
                        captured.append((index,logits))
            def capture(m,decoder):return TracedGraph(original_capture(m,decoder),decoder)
            try:
                with patch.object(batching,'capture',capture):generated=runtime.generate(ids)
            finally:handle.remove()
            path=ROOT/f'results/huginn_humaneval_20261126/huginn_bank_v2/full/main/loopcache_huginn-3.5b_d{depth}_b1_greedy.jsonl'
            original=next(json.loads(s) for s in path.read_text().splitlines() if json.loads(s)['sample_id']==args.sample and json.loads(s)['repeat']==0)
            if args.mode=='native':assert generated['token_ids']==original['token_ids']
            tokens=generated['token_ids'][0]
            for index,logits in captured:
                if index<128:assert int(logits.argmax())==tokens[index],(index,int(logits.argmax()),tokens[index])
            first=next((i for i,(a,b) in enumerate(zip(tokens,record['token_ids'][0])) if a!=b),None)
            selected=next((logits for index,logits in captured if index==first),None)
            tracked={tokens[first],record['token_ids'][0][first]} if first is not None else set()
            row=dict(mode=args.mode,sample_id=args.sample,depth=depth,ar_spec_exact=tokens==record['token_ids'][0],
                first_divergence_token=first+1 if first is not None else None,original_spec_reproduced=generated['token_ids']==original['token_ids'],
                ar_at_divergence=describe(baseline_logits[first],runtime.tokenizer,tracked) if first is not None else None,
                draft_at_divergence=describe(selected,runtime.tokenizer,tracked) if selected is not None else None,
                all_final_decisions_equal_own_argmax=True,token_ids=tokens)
            cases.append(row)
            write_json(out/'summary.json',dict(comparisons=cases,ar_reproduced=True,diagnostic_only=True))
            print(json.dumps({k:v for k,v in row.items() if k!='token_ids'}),flush=True)


if __name__=='__main__':main()
