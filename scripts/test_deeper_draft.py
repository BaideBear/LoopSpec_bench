"""Measure shallow/deep drafts using real branch reuse and serial native layers."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import digest,git_revision,read_json,write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    parser.add_argument('--samples',type=int,default=5);parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--dataset',choices=['gsm8k','math500','humaneval'])
    parser.add_argument('--tag',default='full');args=parser.parse_args()
    import torch
    from bench.deep_draft import DenseLoopModel,speculate
    from bench.ifm_loopspec import IfmLoopModel,PIPELINE_PATH
    settings=read_json(ROOT/'configs/deeper_draft.json')
    assert args.model in settings['models']
    is_moe=args.model.startswith('ifm-')
    if is_moe:
        from bench.ifm_native import load_model,SOURCE
        key=args.model.removeprefix('ifm-')
        definition=next(m for m in read_json(ROOT/'configs/speculation_ifm_suite.json')['models'] if m['key']==key)
        path=ROOT/definition['directory']
        native,tokenizer,config=load_model(path,definition['parameters'])
        adapter=IfmLoopModel(native,tokenizer,config)
        identity=dict(repo=definition['repo'],revision=definition['revision'],ifm_commit=git_revision(SOURCE),
            manifest_sha256=read_json(path/'artifact_manifest.json')['manifest_sha256'])
        dtype='bfloat16';runtime=None
    else:
        from bench.worker import ReferenceRuntime
        dirname={'ouro-1.4b':'Ouro-1.4B','ouro-2.6b':'Ouro-2.6B','huginn-3.5b':'Huginn-3.5B'}[args.model]
        path=ROOT/'models'/dirname;dtype='bfloat16' if args.model=='huginn-3.5b' else 'float16'
        job=dict(model=args.model,dtype=dtype,max_context_tokens=2048,seed=settings['seed'],max_new_tokens=args.tokens,total_depth=32)
        runtime=ReferenceRuntime(job,path)
        adapter=DenseLoopModel(runtime,'huginn' if args.model=='huginn-3.5b' else 'ouro')
        native=runtime.model;tokenizer=runtime.tokenizer
        manifest=read_json(path/'benchmark_manifest.json');assert manifest['weights_verified']
        identity=dict(manifest_sha256=manifest['manifest_sha256'],directory=str(path.relative_to(ROOT)))
    native.requires_grad_(False)
    depth=adapter.depth;q,h,t=depth//4,depth//2,3*depth//4
    adapter.readout_depths=(q,h,t,depth)
    source=ROOT/'data/loopspec_bench/fixed_samples_with_humaneval_canonical.json'
    samples=read_json(source)['records']
    selected=[r for d in ([args.dataset] if args.dataset else settings['datasets'])
              for r in [v for v in samples if v['dataset']==d][:args.samples]]
    versions={k:importlib.metadata.version(k) for k in ('torch','transformers')}
    sources=(ROOT/'bench/deep_draft.py',ROOT/'bench/ifm_loopspec.py',ROOT/'bench/ifm_native.py',ROOT/'bench/huginn_state.py',Path(__file__).resolve())
    protocol=dict(model=args.model,moe=is_moe,total_depth=depth,draft_depths=[q,h,t],dual_depths=[[q,h],[h,t]],
        dtype=dtype,mode='greedy',max_new_tokens=args.tokens,ignore_eos=True,seed=settings['seed'],batch_size=1,
        identity=identity,versions=versions,data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        loopspec_commit=git_revision(ROOT/'third_party/loopspec'),pipeline_sha256=hashlib.sha256(PIPELINE_PATH.read_bytes()).hexdigest(),
        executor='unmodified continue_pipelined and branch executor, explicit-depth diagnostic schedule; serial native layers',
        adapter_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},performance_claim=False)
    out=ROOT/'results/deeper_draft_20261127'/args.tag/args.model;out.mkdir(parents=True,exist_ok=True)
    write_json(out/'protocol.json',protocol)
    for sample in selected:
        ids=tokenizer.encode(sample['prompt'],bos=True,eos=False) if is_moe else sample['input_ids_by_model'][args.model]
        assert len(ids)+args.tokens<=2048
        dest=out/sample['dataset']/sample['id'].replace(':','_');dest.mkdir(parents=True,exist_ok=True)
        common=dict(sample_id=sample['id'],dataset=sample['dataset'],input_ids=ids,input_sha256=digest(ids),protocol=protocol)
        with torch.inference_mode():
            ar_path=dest/'ar.json'
            if ar_path.exists():
                ar=read_json(ar_path);assert ar['protocol']==protocol and ar['input_ids']==ids
                target=ar['token_ids']
            else:
                started=time.monotonic();target,events=adapter.ar(ids,args.tokens)
                checks=[]
                if is_moe:
                    # The previous entire cached sequence is an independent
                    # regression control, while official no-cache checks expose
                    # the known BF16 shape-dependent differences separately.
                    legacy=ROOT/'results/ifm_moe_suite_20261127'/key/'full'/sample['dataset']/sample['id'].replace(':','_')/'ar.json'
                    old=read_json(legacy)
                    legacy_exact=old['input_ids']==ids and old['token_ids'][:args.tokens]==target
                    assert legacy_exact,'Unchanged MoE target differs from previous experiment'
                    for i in range(min(3,args.tokens)):
                        result,_,_=native(torch.tensor([ids+target[:i]],device=adapter.device),multi_segments=False)
                        logits=result[0,-1].float().cpu();cached=events[i]['logits'].float()
                        checks.append(dict(index=i,kind='official_full_prefix',same_argmax=int(logits.argmax())==target[i],
                            max_logit_diff=float((logits-cached).abs().max())))
                        if i==0:assert torch.equal(logits,cached)
                else:
                    budget=args.tokens if args.tag=='pilot' else min(16,args.tokens)
                    reference=runtime.generate(ids,baseline=True,budget=budget)['token_ids'][0]
                    legacy_exact=reference==target[:budget]
                    assert legacy_exact,'Dense native forward differs from diagnostic layer adapter'
                    checks.append(dict(kind='native_cached_forward',tokens=budget,full_sequence_exact=legacy_exact))
                ar=dict(**common,token_ids=target,control_checks=checks,target_regression_exact=legacy_exact,
                    wall_seconds=time.monotonic()-started)
                write_json(ar_path,ar);print('AR',sample['id'],'native-control',legacy_exact,flush=True)
            configurations=[(q,None),(h,None),(t,None),(q,h),(h,t)]
            for first,second in configurations:
                label=str(first) if second is None else f'{first}:{second}'
                file=dest/('d'+label.replace(':','_')+'.json')
                if file.exists():
                    r=read_json(file);assert r['protocol']==protocol and r['input_ids']==ids
                    continue
                started=time.monotonic();generated,executor=speculate(adapter,ids,args.tokens,first,second)
                events=executor.events;c=executor.counts
                assert len(events)==c['final_verifications']==args.tokens-1
                assert c['started_branches']==c['discarded_branches']
                assert [e['prediction'] for e in events]==generated[1:]
                eos_id=tokenizer.eos_id if is_moe else tokenizer.eos_token_id
                eos=next((i+1 for i,v in enumerate(generated) if v==eos_id),None)
                pre=[e for e in events if eos is None or e['index']<eos]
                r=dict(**common,setting=label,token_ids=generated,ar_spec_exact=generated==target,counts=c,
                    verification_events=events,first_eos_output_token=eos,pre_eos_verifications=len(pre),
                    pre_eos_x1_accepted=sum(e['first']==e['prediction'] for e in pre),
                    pre_eos_x2_accepted=sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in pre),
                    x1_acceptance=c['x1_accepted']/c['final_verifications'],
                    combined_acceptance=(c['x1_accepted']+c['x2_accepted'])/c['final_verifications'],
                    wall_seconds=time.monotonic()-started)
                write_json(file,r)
                print(json.dumps({k:r[k] for k in ('sample_id','setting','ar_spec_exact','x1_acceptance','combined_acceptance','wall_seconds')}),flush=True)
            adapter.base.clear();torch.cuda.empty_cache()
    print('COMPLETED',args.model,args.tag,flush=True)


if __name__=='__main__':main()
