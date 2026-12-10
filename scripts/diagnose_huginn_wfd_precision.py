"""Same-framework AR/speculation comparison with BF16 values upcast to FP32."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--sample',required=True);a=p.parse_args()
    import torch
    from bench.worker import WfdRuntime
    job=read_json(ROOT/'configs/latency_huginn.json')
    job.update(model='huginn-3.5b',method='wfd',batch_size=1,mode='greedy',draft_depth=8,
               max_context_tokens=2048,measure_latency=False,wfd_engine='eager')
    runtime=WfdRuntime(job,ROOT/'models/Huginn-3.5B')
    from bench.huginn_wfd import ControlledHuginnBlocks
    bank=runtime.blocks.initial_bank.float()
    freqs=runtime.model.freqs_cis
    runtime.model.to(dtype=torch.float32)
    runtime.model.freqs_cis=freqs
    job['dtype']='float32'
    records=[json.loads(s) for s in (ROOT/'results/huginn_native_ar_20261126/wfd/ar_records.jsonl').read_text().splitlines()]
    source=next(r for r in records if r['sample_id']==a.sample)

    def reset():
        runtime.blocks=ControlledHuginnBlocks(runtime.model,T_total=32,max_seq_len=2048,seed=job['seed'])
        runtime.blocks.initial_bank=bank

    with torch.inference_mode():
        reset();baseline=runtime.generate(source['input_ids'],baseline=True)['token_ids'][0]
        comparisons=[]
        for depth in (8,16):
            runtime.job['draft_depth']=depth;reset()
            generated=runtime.generate(source['input_ids'])
            tokens=generated['token_ids'][0]
            first=next((i+1 for i,(x,y) in enumerate(zip(tokens,baseline)) if x!=y),None)
            comparisons.append(dict(depth=depth,ar_spec_exact=tokens==baseline,first_divergence_token=first,
                token_ids=tokens,n_drafts_rejected=generated['n_drafts_rejected']))
    out=ROOT/'results/huginn_native_ar_20261126/fp32_eager'/a.sample.replace(':','_')
    out.mkdir(parents=True,exist_ok=True)
    result=dict(sample_id=a.sample,baseline_tokens=baseline,comparisons=comparisons,
        protocol='Same BF16-rounded weights and initial bank upcast to FP32, native eager WFD/AR, graph disabled because varlen Flash does not support FP32',
        diagnostic_only=True)
    write_json(out/'summary.json',result)
    print(json.dumps({**result,'baseline_tokens':'saved in file','comparisons':[{k:v for k,v in r.items() if k!='token_ids'} for r in comparisons]},indent=2),flush=True)


if __name__=='__main__':main()
