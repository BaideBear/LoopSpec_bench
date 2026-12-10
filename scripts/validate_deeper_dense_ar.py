"""Independent complete native no-draft forward control for dense adapters."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);args=parser.parse_args()
    import torch
    from bench.worker import ReferenceRuntime
    base=ROOT/'results/deeper_draft_20261127/full'/args.model
    paths=sorted(base.glob('*/*/ar.json'));assert len(paths)==15
    protocol=read_json(paths[0])['protocol']
    dtype=protocol['dtype']
    job=dict(model=args.model,dtype=dtype,max_context_tokens=2048,seed=20261125,max_new_tokens=128,total_depth=32)
    runtime=ReferenceRuntime(job,ROOT/protocol['identity']['directory'])
    rows=[]
    with torch.inference_mode():
        for path in paths:
            ar=read_json(path);assert ar['protocol']==protocol
            native=runtime.generate(ar['input_ids'],baseline=True)['token_ids'][0]
            exact=native==ar['token_ids']
            row=dict(sample_id=ar['sample_id'],input_sha256=ar['input_sha256'],token_ids=native,
                adapter_ar_exact=exact,first_difference=next((i+1 for i,(a,b) in enumerate(zip(native,ar['token_ids'])) if a!=b),None),
                adapter_ar_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            rows.append(row);print(args.model,ar['sample_id'],'native128_exact',exact,flush=True)
    write_json(base/'native_ar_control.json',dict(model=args.model,rows=rows,exact=sum(r['adapter_ar_exact'] for r in rows),
        requests=len(rows),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol='Original dense checkpoint complete forward, no draft, native cache, same dtype and position state; 128 tokens'))
    assert all(r['adapter_ar_exact'] for r in rows),'Dense diagnostic AR differs from native full forward'


if __name__=='__main__':main()
