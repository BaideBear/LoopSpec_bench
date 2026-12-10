"""Trace actual greedy WFD decisions and compare same-prefix HF/AR logits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import ROOT, read_json, write_json


def describe(logits,tokenizer,tracked=()):
    values=logits.detach().float().flatten()
    top,ids=values.topk(5)
    return dict(argmax=int(values.argmax()),top_two_margin=float(top[0]-top[1]),
        tracked_logits={str(t):float(values[t]) for t in tracked},
        top_five=[dict(token=int(t),text=tokenizer.decode([int(t)]),logit=float(v)) for t,v in zip(ids,top)])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sample',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    import torch
    from bench.worker import ReferenceRuntime,WfdRuntime
    from bench.depth_probe import DenseTargetCache
    config=read_json(ROOT/'configs/latency_huginn.json')
    config.update(model='huginn-3.5b',method='wfd',batch_size=1,mode='greedy',max_context_tokens=2048,measure_latency=False)
    base=ROOT/'results/huginn_humaneval_20261126/huginn_bank_v2/full'
    reference=next(json.loads(line) for line in (base/'reference/reference_huginn-3.5b_d8_b1_greedy.jsonl').read_text().splitlines()
                   if json.loads(line)['sample_id']==args.sample)
    original={}
    for depth in (8,16):
        original[depth]=next(json.loads(line) for line in (base/f'main/wfd_huginn-3.5b_d{depth}_b1_greedy.jsonl').read_text().splitlines()
                             if json.loads(line)['sample_id']==args.sample and json.loads(line)['repeat']==0)
        assert original[depth]['input_ids']==reference['input_ids']
    destination=(ROOT/args.output).resolve();assert destination.is_relative_to(ROOT)
    destination.mkdir(parents=True,exist_ok=True)
    runtime=ReferenceRuntime(config,ROOT/'models/Huginn-3.5B')
    from bench.huginn_wfd import ControlledHuginnBlocks,HuginnBlocksCudaGraph
    from src.decoding import fa4_attention
    fa4_attention.set_backend('torch')
    from src.decoding.acceptance import TokenSampler
    from src.decoding.state import ActiveToken
    hf_logits={}
    length=len(reference['input_ids'])
    controls=Counter()
    with torch.inference_mode():
        cache=DenseTargetCache()
        ids=torch.tensor([reference['input_ids']],device='cuda')
        position=0
        for i in range(128):
            count=ids.shape[1]
            result=runtime.model(input_ids=ids,past_key_values=cache,use_cache=True,num_steps=32,
                input_states=runtime.initial_bank[:,position:position+count].clone(),
                cache_position=torch.arange(position,position+count,device='cuda'))
            logits=result.logits[0,-1]
            assert int(logits.argmax())==reference['token_ids'][0][i]
            hf_logits[i]=logits.cpu()
            controls['hf_reference_matches']+=1
            ids=torch.tensor([[reference['token_ids'][0][i]]],device='cuda');position+=count
        del cache
        actual=[]
        for depth in (8,16):
            job=dict(config,draft_depth=depth,wfd_engine='cuda_graph')
            wfd=WfdRuntime.__new__(WfdRuntime)
            wfd.job,wfd.total_depth,wfd.model,wfd.tokenizer=job,32,runtime.model,runtime.tokenizer
            wfd.blocks=HuginnBlocksCudaGraph(runtime.model,T_total=32,max_seq_len=2048,seed=config['seed'])
            assert torch.equal(wfd.blocks.initial_bank,runtime.initial_bank)
            events={}
            old_call,old_verify,old_draft=TokenSampler.__call__,TokenSampler.verify,TokenSampler.draft

            def record(logits,position,kind,selected):
                argmax=int(logits.argmax())
                assert selected==argmax,(kind,selected,argmax)
                controls[kind+'_argmax_checks']+=1
                index=position-length
                if index not in events:
                    tracked=set([argmax,int(hf_logits[index].argmax())]) if index in hf_logits else {argmax}
                    events[index]=dict(kind=kind,**describe(logits,runtime.tokenizer,tracked),
                        hf=describe(hf_logits[index],runtime.tokenizer,tracked) if index in hf_logits else None,
                        max_abs_logit_diff=float((logits.detach().float().cpu()-hf_logits[index]).abs().max()) if index in hf_logits else None)

            def choose(self,logits,position):
                assert self.is_greedy
                selected=old_call(self,logits,position);record(logits,position,'direct',selected);return selected

            def verify(self,token,probs,logits,position):
                assert self.is_greedy
                result=old_verify(self,token,probs,logits,position)
                record(logits,position,'verify',result[1]);return result

            def draft(self,logits,position):
                assert self.is_greedy
                result=old_draft(self,logits,position)
                assert result[0]==int(logits.argmax()) and result[1] is None
                controls['draft_argmax_checks']+=1
                return result

            with patch.object(TokenSampler,'__call__',choose),patch.object(TokenSampler,'verify',verify),patch.object(TokenSampler,'draft',draft):
                generated=wfd.generate(reference['input_ids'])
            assert generated['token_ids']==original[depth]['token_ids'],'Tracing changed full WFD sequence'
            differences=[i for i,(a,b) in enumerate(zip(generated['token_ids'][0],reference['token_ids'][0])) if a!=b]
            first=differences[0] if differences else None
            case=dict(depth=depth,first_divergence_token=first+1 if first is not None else None,
                reproduced_existing_full_sequence=True,greedy_checks_all_passed=True,
                first_divergence=events[first] if first is not None else None,
                recorded_positions=len(events))
            actual.append(case)
            write_json(destination/f'wfd_d{depth}.json',dict(case=case,events=events))
            wfd.blocks=None;torch.cuda.empty_cache()
        # Replay the HF target token path through sequential P/R/C blocks.
        teacher={}
        for dtype in (torch.bfloat16,torch.float32):
            if runtime.model.dtype!=dtype:
                # Module.to(dtype) also casts the complex RoPE buffer; preserve it.
                freqs=runtime.model.freqs_cis
                runtime.model.to(dtype=dtype)
                runtime.model.freqs_cis=freqs
            runtime.initial_bank=runtime.initial_bank.to(dtype)
            blocks=ControlledHuginnBlocks(runtime.model,T_total=32,max_seq_len=2048,seed=config['seed'])
            # Keep the exact BF16 weight/state values when upcasting; only arithmetic precision changes.
            blocks.initial_bank=runtime.initial_bank
            inputs=torch.tensor([reference['input_ids']],device='cuda')
            state,initial=blocks.prefill(inputs,32,32)
            target_cache=DenseTargetCache()
            native=runtime.model(input_ids=inputs,num_steps=32,past_key_values=target_cache,use_cache=True,
                input_states=runtime.initial_bank[:,:length].clone())
            selected=[]
            for i in range(128):
                if i==0:
                    a,b=native.logits[0,-1],initial
                else:
                    position=length+i-1;token=reference['token_ids'][0][i-1]
                    ids=torch.tensor([[token]],device='cuda')
                    native=runtime.model(input_ids=ids,num_steps=32,past_key_values=target_cache,use_cache=True,
                        cache_position=torch.tensor([position],device='cuda'),
                        input_states=runtime.initial_bank[:,position:position+1].clone())
                    hidden,injected=blocks._prelude_forward(state.kv_cache,token,position)
                    active=ActiveToken(token_id=token,position=position,role='verify')
                    active.hidden,active.static_state,active.step=hidden,injected,0
                    for _ in range(32):blocks._advance_core([active],state.kv_cache)
                    a,b=native.logits[0,-1],blocks._coda_logits(state,[active])[0]
                tracked=set([int(a.argmax()),int(b.argmax()),reference['token_ids'][0][i]])
                selected.append(dict(token_index=i+1,hf=describe(a,runtime.tokenizer,tracked),
                    sequential_blocks=describe(b,runtime.tokenizer,tracked),
                    same_argmax=int(a.argmax())==int(b.argmax()),max_abs_logit_diff=float((a.float()-b.float()).abs().max())))
            teacher[str(dtype)]=dict(positions=128,argmax_matches=sum(r['same_argmax'] for r in selected),
                disagreements=[r for r in selected if not r['same_argmax']],
                at_observed_wfd_divergences=[selected[c['first_divergence_token']-1] for c in actual if c['first_divergence_token']])
            write_json(destination/f'teacher_{str(dtype).split(".")[-1]}.json',dict(summary=teacher[str(dtype)],positions=selected))
            del blocks,target_cache
            torch.cuda.empty_cache()
        summary=dict(sample_id=args.sample,actual_wfd=actual,controls=dict(controls),teacher_forced=teacher,
            sampling='greedy argmax; every actual call/draft/verify checked',
            fp32_control='Same BF16-rounded weights and initial states upcast to FP32; no claim of original FP32-checkpoint trajectory',
            diagnostic_only=True)
        write_json(destination/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
