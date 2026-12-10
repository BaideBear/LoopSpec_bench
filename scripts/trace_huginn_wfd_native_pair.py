"""Trace full-depth AR and draft decisions inside the same WFD graph engine."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json
from scripts.diagnose_huginn_wfd_logits import describe


def main():
    p=argparse.ArgumentParser();p.add_argument('--sample',required=True);args=p.parse_args()
    import torch
    from bench.worker import WfdRuntime
    job=read_json(ROOT/'configs/latency_huginn.json')
    job.update(model='huginn-3.5b',method='wfd',batch_size=1,mode='greedy',draft_depth=8,max_context_tokens=2048,measure_latency=False)
    runtime=WfdRuntime(job,ROOT/'models/Huginn-3.5B')
    from src.decoding.acceptance import TokenSampler
    from bench.huginn_wfd import HuginnBlocksCudaGraph
    ar_record=next(json.loads(s) for s in (ROOT/'results/huginn_native_ar_20261126/wfd/ar_records.jsonl').read_text().splitlines() if json.loads(s)['sample_id']==args.sample)
    ids=ar_record['input_ids'];length=len(ids)
    original_call,original_verify=TokenSampler.__call__,TokenSampler.verify
    native_logits={};spec_events={};mode='ar'

    def save(logits,position,selected):
        assert selected==int(logits.argmax())
        index=position-length
        if mode=='ar':native_logits[index]=logits.detach().float().cpu()
        elif index in native_logits and index not in spec_events:
            target=native_logits[index]
            tracked={int(logits.argmax()),int(target.argmax())}
            spec_events[index]=dict(spec=describe(logits,runtime.tokenizer,tracked),
                native_ar=describe(target,runtime.tokenizer,tracked),
                max_abs_logit_diff=float((logits.detach().float().cpu()-target).abs().max()))

    def choose(self,logits,position):
        assert self.is_greedy
        result=original_call(self,logits,position);save(logits,position,result);return result

    def verify(self,token,probs,logits,position):
        assert self.is_greedy
        result=original_verify(self,token,probs,logits,position);save(logits,position,result[1]);return result

    with torch.inference_mode(),patch.object(TokenSampler,'__call__',choose),patch.object(TokenSampler,'verify',verify):
        generated=runtime.generate(ids,baseline=True)
        assert generated['token_ids']==ar_record['token_ids']
        cases=[]
        for depth in (8,16):
            mode='spec';spec_events={};runtime.job['draft_depth']=depth
            runtime.blocks=HuginnBlocksCudaGraph(runtime.model,T_total=32,max_seq_len=2048,seed=job['seed'])
            generated=runtime.generate(ids)
            path=ROOT/f'results/huginn_humaneval_20261126/huginn_bank_v2/full/main/wfd_huginn-3.5b_d{depth}_b1_greedy.jsonl'
            original=next(json.loads(s) for s in path.read_text().splitlines() if json.loads(s)['sample_id']==args.sample and json.loads(s)['repeat']==0)
            assert generated['token_ids']==original['token_ids']
            first=next((i for i,(a,b) in enumerate(zip(generated['token_ids'][0],ar_record['token_ids'][0])) if a!=b),None)
            cases.append(dict(depth=depth,first_divergence_token=first+1 if first is not None else None,
                same_framework=True,engine='cuda_graph',first_divergence=spec_events[first] if first is not None else None))
    output=ROOT/'results/huginn_native_ar_20261126/wfd_logits'/args.sample.replace(':','_')
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'summary.json',dict(sample_id=args.sample,cases=cases,native_ar_reproduced=True,spec_full_sequences_reproduced=True,
        all_decisions_equal_own_argmax=True,protocol='Same WFD graph R implementation and weights; AR and speculation share the same committed input prefix before first divergence'))
    print(json.dumps(read_json(output/'summary.json'),indent=2),flush=True)


if __name__=='__main__':main()
