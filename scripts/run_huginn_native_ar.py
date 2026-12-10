"""Compare Huginn speculation with the same framework's full-depth AR path."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import digest,read_json,write_json


def first_difference(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['wfd','loopspec','copyloop','loopcache'],required=True)
    args=p.parse_args()
    import torch
    from bench.worker import WfdRuntime,ServerRuntime,LoopCacheRuntime
    job=read_json(ROOT/'configs/latency_huginn.json')
    out=ROOT/'results/huginn_native_ar_20261126'/args.method
    out.mkdir(parents=True,exist_ok=True)
    if (out/'ar_records.jsonl').exists():raise FileExistsError('Choose a fresh native AR directory')
    job.update(model='huginn-3.5b',method=args.method,batch_size=1,mode='greedy',max_context_tokens=2048,
        draft_depth=8,measure_latency=False,server_log=str(out/'server.log'),
        port=34200+int(os.environ.get('CUDA_VISIBLE_DEVICES','0')))
    base=ROOT/'results/huginn_humaneval_20261126/huginn_bank_v2/full'
    references=[json.loads(s) for s in (base/'reference/reference_huginn-3.5b_d8_b1_greedy.jsonl').read_text().splitlines()]
    assert len(references)==15
    runtime=ServerRuntime(job,ROOT/'models/Huginn-3.5B',baseline=True) if args.method in ('loopspec','copyloop') else \
        (WfdRuntime if args.method=='wfd' else LoopCacheRuntime)(job,ROOT/'models/Huginn-3.5B')
    try:
        results=[]
        with torch.inference_mode(),(out/'ar_records.jsonl').open('x') as stream:
            for reference in references:
                ids=reference['input_ids']
                if args.method=='loopcache':
                    from loopcache.batching.attention import indexed_batch_attention
                    model=runtime.model
                    with model.attention_context():prepared=model.prepare_batch([ids],128,job['seed'],256)
                    current=int(prepared.logits.argmax())
                    tokens=[current]
                    model._batch_engine=SimpleNamespace(attention=lambda q,k,v,cache,slots,positions,valid:
                        indexed_batch_attention(model,q,k,v,cache,slots,positions,valid))
                    try:
                        for index in range(127):
                            positions=torch.tensor([[len(ids)+index]],device=model.device)
                            valid=torch.ones_like(positions,dtype=torch.bool)
                            hidden,injected=model.initialize_rows(torch.tensor([[current]],device=model.device),positions,prepared.cache,valid)
                            for depth in range(32):hidden=model.advance_rows(hidden,injected,positions,depth,prepared.cache,valid)
                            hidden=model.finish_rows(hidden,positions,prepared.cache,valid)
                            current=int(model.model.lm_head(hidden).argmax())
                            tokens.append(current)
                    finally:model._batch_engine=None
                    generated=dict(token_ids=[tokens],baseline_path='native BatchModel row operations + indexed Triton attention, width=1, full-depth only; diagnostic adapter')
                else:
                    generated=runtime.generate(ids,baseline=True)
                row=dict(model='huginn-3.5b',method=args.method,sample_id=reference['sample_id'],dataset=reference['dataset'],
                    input_ids=ids,input_sha256=digest(ids),model_manifest_sha256=reference['model_manifest_sha256'],
                    dtype='bfloat16',seed=job['seed'],baseline=True,**generated)
                assert len(row['token_ids'])==1 and len(row['token_ids'][0])==128
                stream.write(json.dumps(row)+'\n');stream.flush();results.append(row)
                print(args.method,reference['sample_id'],'AR HF exact',row['token_ids']==reference['token_ids'],flush=True)
        comparisons=[]
        for depth in (8,16):
            rows=[json.loads(s) for s in (base/f'main/{args.method}_huginn-3.5b_d{depth}_b1_greedy.jsonl').read_text().splitlines()]
            selected={r['sample_id']:r for r in rows if r['repeat']==0}
            for row,ref in zip(results,references):
                spec=selected[row['sample_id']]
                assert row['input_ids']==spec['input_ids']
                comparisons.append(dict(sample_id=row['sample_id'],dataset=row['dataset'],draft_depth=depth,
                    ar_spec_exact=row['token_ids']==spec['token_ids'],
                    ar_spec_first_divergence=first_difference(row['token_ids'][0],spec['token_ids'][0]),
                    ar_hf_exact=row['token_ids']==ref['token_ids'],
                    ar_hf_first_divergence=first_difference(row['token_ids'][0],ref['token_ids'][0])))
        summary=dict(method=args.method,comparisons=comparisons,samples=15,
            ar_hf_exact_samples=sum(r['token_ids']==ref['token_ids'] for r,ref in zip(results,references)),
            exact_by_draft_depth={str(d):sum(c['ar_spec_exact'] for c in comparisons if c['draft_depth']==d) for d in (8,16)},
            protocol='Same pinned weights, BF16, input token IDs, 32 recurrences, position state bank and seed; one serial AR per prompt',
            baseline_adapter='LoopCache full-depth width=1 with native indexed Triton; no public AR decoder' if args.method=='loopcache' else 'Framework existing AR entry point, draft disabled',
            diagnostic_only=True)
        write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    finally:
        if hasattr(runtime,'close'):runtime.close()


if __name__=='__main__':main()
