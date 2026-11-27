"""Run IFM native/cache controls and actual LoopSpec final-verification counts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.common import digest,read_json,write_json,git_revision


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['gsm8k','math500','humaneval'],default='gsm8k')
    parser.add_argument('--samples',type=int,default=5)
    parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--configs')
    parser.add_argument('--model',choices=['huginn','ouro','middle','middle_injection'],default='huginn')
    parser.add_argument('--suite',action='store_true')
    parser.add_argument('--sample-start',type=int,default=0)
    parser.add_argument('--tag',default='full')
    parser.add_argument('--native-check-tokens',type=int,default=3)
    args=parser.parse_args()
    import torch
    import importlib.metadata
    from bench.ifm_native import load_model,SOURCE
    from bench.ifm_loopspec import IfmLoopModel,PIPELINE_PATH
    is_suite=args.suite or args.model!='huginn'
    if is_suite:
        suite=read_json(ROOT/'configs/speculation_ifm_suite.json')
        definition=next(m for m in suite['models'] if m['key']==args.model)
        path=ROOT/definition['directory']
        source_info=dict(repo_id=definition['repo'],revision=definition['revision'])
        expected_parameters=definition['parameters']
        out=ROOT/'results/ifm_moe_suite_20261127'/args.model/args.tag/args.dataset
    else:
        path=ROOT/'models/IFM-MoE-Huginn-500B'
        source_info=read_json(ROOT/'local/ifm/model_source.json')
        expected_parameters=8_783_251_968
        out=ROOT/'results/ifm_moe_loopspec_20261127'/args.tag/args.dataset
    out.mkdir(parents=True,exist_ok=True)
    model,tokenizer,config=load_model(path,expected_parameters=expected_parameters)
    model.requires_grad_(False)
    adapter=IfmLoopModel(model,tokenizer,config)
    source=ROOT/'data/loopspec_bench/fixed_samples_with_humaneval_canonical.json'
    panel=[r for r in read_json(source)['records'] if r['dataset']==args.dataset]
    records=panel[args.sample_start:args.sample_start+args.samples]
    assert records and args.tokens>0
    if args.configs is None:
        quarter,half=config.loop_times//4,config.loop_times//2
        args.configs=f'{quarter},{half},{quarter}:{half}' if is_suite else '1,2,4,1:4'
    manifest=read_json(path/'artifact_manifest.json')
    protocol=dict(model=source_info['repo_id'],revision=source_info['revision'],dtype='bfloat16',
        manifest_sha256=manifest['manifest_sha256'],ifm_commit=git_revision(SOURCE),
        loopspec_commit=git_revision(ROOT/'third_party/loopspec'),
        pipeline_sha256=hashlib.sha256(PIPELINE_PATH.read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),loop_times=config.loop_times,
        num_experts=config.num_experts,top_k=config.num_activated_experts,
        attention='PyTorch SDPA (A800) substituted for IFM FlashAttention 3',experts='IFM sequential GEMM backend',
        rmsnorm='compiled unmodified IFM CUDA kernel',architecture=config.arch,
        initial_state=(config.huginn_state_init if config.arch=='huginn' else 'input'),
        injection=(config.huginn_input_injection if config.arch=='huginn' else config.loop_input_injection),
        resident_parameters=sum(p.numel() for p in model.parameters()),
        native_parameter_counts=list(model.num_parameters()),
        prelude_layers=adapter.start,core_layers=adapter.end-adapter.start,coda_layers=len(model.layers)-adapter.end,
        executor='unmodified LoopSpec continue_pipelined + IFM layer/cache executor; serial lane arithmetic',
        environment={name:importlib.metadata.version(name) for name in ('torch','transformers','triton','typeguard')},
        adapter_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (ROOT/'bench/ifm_native.py',ROOT/'bench/ifm_loopspec.py',Path(__file__).resolve())},
        performance_claim=False,max_new_tokens=args.tokens,ignore_eos=True,batch_size=1)
    write_json(out/'protocol.json',protocol)
    for record in records:
        ids=tokenizer.encode(record['prompt'],bos=True,eos=False)
        assert len(ids)+args.tokens<=2048
        dest=out/record['id'].replace(':','_');dest.mkdir(parents=True,exist_ok=True)
        common=dict(sample_id=record['id'],dataset=record['dataset'],input_ids=ids,input_sha256=digest(ids),
                    prompt_sha256=digest(record['prompt']),protocol=protocol)
        with torch.inference_mode():
            baseline_path=dest/'ar.json'
            if baseline_path.exists():
                saved=read_json(baseline_path)
                assert saved['protocol']==protocol and saved['input_ids']==ids
                target=saved['token_ids']
            else:
                started=time.monotonic()
                target,events=adapter.ar(ids,args.tokens)
                # Compare to IFM's actual whole-prefix forward, separately from
                # the native-operator serial cached AR baseline used above.
                reference=[]
                for i in range(min(args.native_check_tokens,args.tokens)):
                    result,aux,cache=model(torch.tensor([ids+target[:i]],device=adapter.device),multi_segments=False,cache=None)
                    assert cache is None and aux is None
                    logits=result[0,-1];prediction=int(logits.argmax())
                    expected=target[i]
                    top,indices=logits.topk(2)
                    delta=float((logits.float().cpu()-events[i]['logits'].float()).abs().max())
                    if i==0:assert delta==0.,'Adapted prefill differs from official full forward'
                    reference.append(dict(index=i+1,native=prediction,cached_ar=expected,same_argmax=prediction==expected,
                        native_margin=float(top[0]-top[1]),max_abs_logit_diff=delta))
                write_json(baseline_path,dict(**common,token_ids=target,wall_seconds=time.monotonic()-started,
                    native_full_prefix_checks=reference,native_full_prefix_argmax_matches=sum(r['same_argmax'] for r in reference)))
                print('AR',record['id'],'native_prefix',sum(r['same_argmax'] for r in reference),'/',len(reference),flush=True)
            for setting in args.configs.split(','):
                file=dest/('d'+setting.replace(':','_')+'.json')
                if file.exists():
                    saved=read_json(file)
                    assert saved['protocol']==protocol and saved['input_ids']==ids
                    continue
                depths=list(map(int,setting.split(':')))
                started=time.monotonic()
                generated,executor=adapter.speculate(ids,args.tokens,*depths)
                counts=executor.counts
                assert counts['final_verifications']==args.tokens-1
                assert counts['x1_accepted']+counts['x1_rejected']==counts['final_verifications']
                assert len(executor.events)==args.tokens-1
                assert [e['prediction'] for e in executor.events]==generated[1:]
                first=next((i+1 for i,(x,y) in enumerate(zip(target,generated)) if x!=y),None)
                result=dict(**common,setting=setting,token_ids=generated,ar_spec_exact=generated==target,
                    first_divergence_token=first,counts=counts,verification_events=executor.events,
                    acceptance_rate=counts['x1_accepted']/counts['final_verifications'],
                    combined_acceptance_rate=(counts['x1_accepted']+counts['x2_accepted'])/counts['final_verifications'],
                    wall_seconds=time.monotonic()-started)
                eos=next((i+1 for i,token in enumerate(generated) if token==tokenizer.eos_id),None)
                before=[e for e in executor.events if eos is None or e['index']<eos]
                result.update(first_eos_output_token=eos,unique_output_tokens=len(set(generated)),
                    pre_eos_verifications=len(before),pre_eos_x1_accepted=sum(e['first']==e['prediction'] for e in before),
                    pre_eos_x2_accepted=sum(e['first']!=e['prediction'] and e['second']==e['prediction'] for e in before))
                write_json(file,result)
                print(json.dumps({k:result[k] for k in ('sample_id','setting','acceptance_rate','combined_acceptance_rate','ar_spec_exact','first_divergence_token','wall_seconds')}),flush=True)
            adapter.base.clear()
            torch.cuda.empty_cache()
    print('completed',args.dataset,args.tag,flush=True)


if __name__=='__main__':main()
