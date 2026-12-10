"""Check cached IFM semantics against native full-prefix forward in FP32."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import read_json,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full-prompts',action='store_true')
    parser.add_argument('--allow-tf32',action='store_true',help='Reproduce the upstream runtime precision policy')
    parser.add_argument('--model',choices=['huginn','ouro','middle','middle_injection'],default='huginn')
    parser.add_argument('--suite',action='store_true')
    args=parser.parse_args()
    import torch
    from bench.ifm_native import load_model
    from bench.ifm_loopspec import IfmLoopModel
    is_suite=args.suite or args.model!='huginn'
    if is_suite:
        definition=next(m for m in read_json(ROOT/'configs/speculation_ifm_suite.json')['models'] if m['key']==args.model)
        path=ROOT/definition['directory']
        output=ROOT/'results/ifm_moe_suite_20261127'/args.model
        expected=definition['parameters']
    else:
        path=ROOT/'models/IFM-MoE-Huginn-500B'
        output=ROOT/'results/ifm_moe_loopspec_20261127'
        expected=8_783_251_968
    model,tokenizer,config=load_model(path,expected_parameters=expected)
    model.to(dtype=torch.float32)
    # The upstream loader enables TF32. Disable it for this semantic control:
    # different GEMM row counts otherwise retain only TF32 input precision.
    torch.backends.cuda.matmul.allow_tf32=args.allow_tf32
    torch.backends.cudnn.allow_tf32=args.allow_tf32
    model.requires_grad_(False)
    adapter=IfmLoopModel(model,tokenizer,config)
    data=read_json(ROOT/'data/loopspec_bench/fixed_samples_with_humaneval_canonical.json')['records']
    selected=[next(r for r in data if r['dataset']==d) for d in ('gsm8k','math500','humaneval')]
    rows=[]
    with torch.inference_mode():
        for record in selected:
            # A compact prefix keeps the diagnostic inexpensive; the official
            # prompt and full BF16 comparisons are preserved separately.
            ids=tokenizer.encode(record['prompt'],bos=True,eos=False)
            if not args.full_prompts:ids=ids[-32:]
            target,events=adapter.ar(ids,4)
            comparisons=[]
            for i in range(4):
                result,aux,cache=model(torch.tensor([ids+target[:i]],device=adapter.device),multi_segments=False)
                logits=result[0,-1].float().cpu();cached=events[i]['logits']
                comparisons.append(dict(index=i+1,native=int(logits.argmax()),cached=int(cached.argmax()),
                    same_argmax=int(logits.argmax())==int(cached.argmax()),max_abs_logit_diff=float((logits-cached).abs().max())))
            row=dict(sample_id=record['id'],input_ids=ids,comparisons=comparisons)
            rows.append(row)
            print(json.dumps(row),flush=True)
    policy='tf32' if args.allow_tf32 else 'no_tf32'
    name=f'fp32_{policy}_'+('full_prompt_control.json' if args.full_prompts else 'native_control.json')
    if args.allow_tf32 and not args.full_prompts:name='fp32_native_control.json'
    write_json(output/name,
        dict(rows=rows,precision='BF16-rounded weights upcast FP32; native initialization at FP32; both paths identical',
             tf32=args.allow_tf32,full_prompts=args.full_prompts,diagnostic_only=True,positions=sum(len(r['comparisons']) for r in rows),
             argmax_matches=sum(c['same_argmax'] for r in rows for c in r['comparisons'])))


if __name__=='__main__':main()
