"""Capture first-token logits before any speculative acceptance occurs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['loopspec','copyloop','loopcache','reference'],required=True)
    parser.add_argument('--tag',default='prefill')
    args=parser.parse_args()
    from bench.worker import ServerRuntime,LoopCacheRuntime,ReferenceRuntime
    import torch
    destination=ROOT/'results/huginn_divergence_20261126'/args.tag/args.method
    destination.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/huginn_humaneval_20261126/huginn_bank_v2/full/reference/reference_huginn-3.5b_d8_b1_greedy.jsonl'
    cases=[json.loads(line) for line in source.read_text().splitlines() if json.loads(line)['sample_id'] in ('gsm8k:0','gsm8k:1')]
    job=read_json(ROOT/'configs/latency_huginn.json')
    job.update(model='huginn-3.5b',method=args.method,batch_size=1,mode='greedy',max_context_tokens=2048,
               draft_depth=8,measure_latency=False,server_log=str(destination/'server.log'),port=34100+int(os.environ.get('CUDA_VISIBLE_DEVICES','0')))
    if args.method in ('loopspec','copyloop'):
        backend=ROOT/'local/huginn_prefill_trace'/args.tag/args.method
        if backend.exists():raise FileExistsError(backend)
        original=ROOT/'local/huginn_backends'/args.method
        shutil.copytree(original/'sglang_recurrent',backend/'sglang_recurrent',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        path=backend/'sglang_recurrent/loopspec/request.py'
        text=path.read_text();old='        return final_output.next_token_logits[-1:]'
        assert text.count(old)==1
        new='''        from pathlib import Path
        import os
        import json
        value=final_output.next_token_logits[-1:].detach().float().cpu().flatten()
        top,ids=value.topk(10)
        payload=dict(argmax=int(value.argmax()), top_two_margin=float(top[0]-top[1]),
            logits_dtype=str(final_output.next_token_logits.dtype),
            top_ten=[dict(token=int(t),logit=float(v)) for t,v in zip(ids,top)])
        from bench.common import digest
        payload['input_sha256']=digest(self.prompt_ids)
        with Path(os.environ['BENCH_HUGINN_PREFILL_LOG']).open('a') as stream:
            stream.write(json.dumps(payload)+'\\n')
        return final_output.next_token_logits[-1:]'''
        path.write_text(text.replace(old,new))
        write_json(backend/'audit_manifest.json',dict(changes='CPU logits tracing only; native logits returned unchanged',
            source_sha256=hashlib.sha256((original/'sglang_recurrent/loopspec/request.py').read_bytes()).hexdigest(),
            traced_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        job.update(diagnostic_counters=True,counter_backend_root=str(backend))
        os.environ['BENCH_HUGINN_PREFILL_LOG']=str(destination/'prefill_logits.jsonl')
        runtime=ServerRuntime(job,ROOT/'models/Huginn-3.5B')
        try:
            warmup_count=len((destination/'prefill_logits.jsonl').read_text().splitlines()) if (destination/'prefill_logits.jsonl').exists() else 0
            rows=[]
            for case in cases:
                output=runtime.generate(case['input_ids'],budget=1)
                row=dict(sample_id=case['sample_id'],actual_first_token=output['token_ids'][0][0],hf_first_token=case['token_ids'][0][0])
                rows.append(row)
            captured=[json.loads(line) for line in (destination/'prefill_logits.jsonl').read_text().splitlines()]
            for row,case in zip(rows,cases):
                selected=[r for r in captured if r['input_sha256']==case['input_sha256']]
                assert len(selected)==1,(case['sample_id'],len(selected))
                logits=selected[0]
                assert row['actual_first_token']==logits['argmax']
                row.update(logits)
                for token in row['top_ten']:token['text']=runtime.tokenizer.decode([token['token']])
            write_json(destination/'summary.json',dict(method=args.method,rows=rows,all_first_tokens_equal_logit_argmax=True))
        finally:runtime.close()
    elif args.method=='loopcache':
        runtime=LoopCacheRuntime(job,ROOT/'models/Huginn-3.5B')
        rows=[]
        with torch.inference_mode(),runtime.model.attention_context():
            for case in cases:
                prepared=runtime.model.prepare_batch([case['input_ids']],128,job['seed'],256)
                values=prepared.logits.detach().float().cpu().flatten();top,ids=values.topk(10)
                rows.append(dict(sample_id=case['sample_id'],argmax=int(values.argmax()),hf_first_token=case['token_ids'][0][0],
                    logits_dtype=str(prepared.logits.dtype),top_two_margin=float(top[0]-top[1]),
                    top_ten=[dict(token=int(t),text=runtime.tokenizer.decode([int(t)]),logit=float(v)) for t,v in zip(ids,top)]))
        write_json(destination/'summary.json',dict(method=args.method,rows=rows))
    else:
        from bench.depth_probe import DenseTargetCache
        runtime=ReferenceRuntime(job,ROOT/'models/Huginn-3.5B')
        rows=[]
        with torch.inference_mode():
            for case in cases:
                ids=torch.tensor([case['input_ids']],device='cuda');length=ids.shape[1]
                result=runtime.model(input_ids=ids,num_steps=32,past_key_values=DenseTargetCache(),use_cache=True,
                                     input_states=runtime.initial_bank[:,:length].clone())
                values=result.logits[0,-1].float().cpu();top,indices=values.topk(10)
                rows.append(dict(sample_id=case['sample_id'],argmax=int(values.argmax()),hf_first_token=case['token_ids'][0][0],
                    logits_dtype=str(result.logits.dtype),top_two_margin=float(top[0]-top[1]),
                    top_ten=[dict(token=int(t),text=runtime.tokenizer.decode([int(t)]),logit=float(v)) for t,v in zip(indices,top)]))
        write_json(destination/'summary.json',dict(method=args.method,rows=rows))
    print(json.dumps(read_json(destination/'summary.json'),indent=2),flush=True)


if __name__=='__main__':main()
