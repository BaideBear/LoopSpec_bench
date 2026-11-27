"""Test Q/K/V maturity and prefix-only channel replacements on HF target paths."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gsm8k", "math500", "humaneval"], required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--positions", type=int, default=63)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    assert output.is_relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "positions.jsonl").exists():
        raise FileExistsError("Choose a fresh probe directory")
    import torch
    from bench.worker import ReferenceRuntime
    from bench.depth_probe import DenseTargetCache, PrefixCache, POLICIES, channel_cosines
    config = read_json(ROOT / "configs/latency_huginn.json")
    job = dict(config, model="huginn-3.5b", max_context_tokens=2048)
    path = ROOT / "models/Huginn-3.5B"
    manifest = read_json(path / "benchmark_manifest.json")
    assert manifest["weights_verified"]
    runtime = ReferenceRuntime(job, path)
    model = runtime.model
    module = sys.modules[type(model).__module__]
    depths = (1, 2, 4, 8, 16, 32)
    draft_depths = depths[:-1]
    ncore = len(model.transformer.core_block)
    npre = len(model.transformer.prelude)
    reference_path = ROOT / "results/huginn_humaneval_20261126/huginn_bank_v2/full/reference/reference_huginn-3.5b_d8_b1_greedy.jsonl"
    sources = [json.loads(line) for line in reference_path.read_text().splitlines()]
    if args.dataset == "gsm8k":
        extra_path = ROOT/"data/loopspec_bench/depth_probe_gsm8k12.json"
        extra = read_json(extra_path)
        for sample in extra["records"]:
            if sample["index"] < 5:
                continue
            ids = runtime.tokenizer.encode(sample["prompt"], add_special_tokens=True)
            sources.append(dict(sample_id=sample["id"],dataset="gsm8k",input_ids=ids,input_sha256=digest(ids),
                                model_manifest_sha256=manifest["manifest_sha256"],token_ids=None))
    sources = [r for r in sources if r["dataset"] == args.dataset][args.start_index:args.start_index+args.samples]
    assert len(sources) == args.samples
    for source in sources:
        assert source["model_manifest_sha256"] == manifest["manifest_sha256"]
        assert digest(source["input_ids"]) == source["input_sha256"]
    status = dict(status="running", dataset=args.dataset, samples=args.samples, positions=args.positions,
        start_index=args.start_index, sample_ids=[r["sample_id"] for r in sources],
        depths=list(depths), seed=job["seed"], dtype="bfloat16", total_depth=32,
        source_file_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        model_manifest_sha256=manifest["manifest_sha256"], gpu=torch.cuda.get_device_name(),
        initialization="fixed capacity 2048, seed 20261125, FP32 truncated normal scaled then BF16",
        scripts_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(),ROOT/"bench/depth_probe.py",ROOT/"bench/huginn_state.py")})
    write_json(output/"status.json",status)
    controls = dict(native_cache_replay_positions=0, target_reference_matches=0,target_reference_checked=0,
                    aligned_final_matches=0, shallow_readout_direct_checks=0)
    hooks = []
    capture = {"enabled": False, "channels": defaultdict(dict), "states": {}}
    original_core = model.core_block_forward

    def core_forward(this, *a, **kw):
        result = original_core(*a, **kw)
        step = int(a[6] if len(a)>6 else kw["current_step"]) + 1
        if capture["enabled"] and step in depths:
            capture["states"][step] = result[0].clone()
        return result

    model.core_block_forward = MethodType(core_forward,model)
    # Observe projection outputs without changing the model's attention calculation.
    for layer, block in enumerate(model.transformer.core_block):
        attn = block.attn
        context = {}

        def before(attention, a, ctx=context):
            ctx["freqs"] = a[1]
            ctx["depth"] = (int(a[2])-npre)//ncore+1

        def projected(projection,a,packed,ctx=context,attention=attn,layer=layer):
            depth = ctx["depth"]
            if not capture["enabled"] or not capture.get("qkv",False) or depth not in depths:
                return
            b,s,_ = packed.shape
            q,k,v=packed.split(attention.chunks,dim=2)
            q=q.view(b,s,attention.n_head,attention.head_dim)
            k=k.view(b,s,attention.n_kv_heads,attention.head_dim)
            v=v.view(b,s,attention.n_kv_heads,attention.head_dim)
            if attention.config.qk_bias:
                qb,kb=attention.qk_bias.split(1,dim=0)
                q,k=(q+qb).to(q.dtype),(k+kb).to(k.dtype)
            q,k=module.apply_rotary_emb_complex_like(q,k,freqs_cis=ctx["freqs"])
            capture["channels"][depth][layer]=dict(q=q.clone(),k=k.clone(),v=v.clone())

        hooks += [attn.register_forward_pre_hook(before),attn.Wqkv.register_forward_hook(projected)]

    def forward(ids,position,cache,steps):
        return model(input_ids=ids, num_steps=steps, use_cache=True, past_key_values=cache,
            input_states=runtime.initial_bank[:,position:position+ids.shape[1]].clone(),
            cache_position=torch.arange(position,position+ids.shape[1],device="cuda"))

    def readout(hidden,position,cache):
        x=model.transformer.ln_f(hidden)
        freqs=model.freqs_cis[:,position:position+1]
        for i,block in enumerate(model.transformer.coda):
            x=block(x,freqs,torch.tensor(-i-1),past_key_values=cache)
        x=model.transformer.ln_f(x)
        return int(model.lm_head(x).float()[0,-1].argmax())

    try:
        with torch.inference_mode(), (output/"positions.jsonl").open("x") as stream:
            for source in sources:
                ids=torch.tensor([source["input_ids"]],device="cuda")
                length=ids.shape[1]
                cache=DenseTargetCache()
                capture["enabled"]=False
                prefill=forward(ids,0,cache,32)
                previous_prediction=int(prefill.logits[0,-1].argmax())
                if source["token_ids"] is not None:
                    assert previous_prediction==source["token_ids"][0][0]
                for offset in range(args.positions):
                    position=length+offset
                    current=previous_prediction
                    one=torch.tensor([[current]],device="cuda")
                    capture.update(enabled=True,qkv=True,channels=defaultdict(dict),states={})
                    target=forward(one,position,cache,32)
                    prediction=int(target.logits[0,-1].argmax())
                    if source["token_ids"] is not None:
                        expected=source["token_ids"][0][offset+1]
                        controls["target_reference_checked"]+=1
                        controls["target_reference_matches"] += int(prediction==expected)
                        assert prediction==expected,(source["sample_id"],offset,"Target replay diverged")
                    previous_prediction=prediction
                    maturity=channel_cosines(capture["channels"],depths,32)
                    aligned_states=dict(capture["states"])
                    capture.update(enabled=False,qkv=False,channels=defaultdict(dict),states={})
                    prefix=PrefixCache(cache,position,"aligned",32,ncore,npre)
                    predictions={"aligned":{d:readout(h,position,prefix) for d,h in aligned_states.items()}}
                    controls["aligned_final_matches"] += int(predictions["aligned"][32]==prediction)
                    assert predictions["aligned"][32]==prediction
                    # Re-run untouched native cache for one sample position as an independent control.
                    if offset==0:
                        capture["enabled"]=False
                        native=module.HuginnDynamicCache()
                        forward(ids,0,native,32)
                        full=forward(one,position,native,32)
                        assert int(full.logits[0,-1].argmax())==prediction
                        controls["native_cache_replay_positions"]+=1
                    for policy in POLICIES[1:]:
                        local=PrefixCache(cache,position,policy,32,ncore,npre)
                        capture.update(enabled=True,qkv=False,states={})
                        forward(one,position,local,16)
                        states=dict(capture["states"])
                        capture["enabled"]=False
                        predictions[policy]={d:readout(states[d],position,local) for d in draft_depths}
                    if offset==0:
                        for policy in POLICIES:
                            for depth in (1,4,8):
                                direct=forward(one,position,PrefixCache(cache,position,policy,32,ncore,npre),depth)
                                assert int(direct.logits[0,-1].argmax())==predictions[policy][depth],(policy,depth,"Readout control")
                                controls["shallow_readout_direct_checks"]+=1
                    record=dict(model="huginn-3.5b",dataset=args.dataset,sample_id=source["sample_id"],offset=offset,
                        absolute_position=position,current_input_token=current,target_token=prediction,input_sha256=source["input_sha256"],
                        maturity=maturity,predictions=predictions)
                    stream.write(json.dumps(record)+"\n");stream.flush()
                    if (offset+1)%16==0 or offset==args.positions-1:
                        print(source["sample_id"],offset+1,"/",args.positions,flush=True)
                del cache
                torch.cuda.empty_cache()
        count=len(sources)*args.positions
        assert controls["target_reference_matches"]==controls["target_reference_checked"]
        assert controls["aligned_final_matches"]==count
        status.update(status="ok",evaluated_positions=count,controls=controls)
    except Exception:
        import traceback
        status.update(status="failed",traceback=traceback.format_exc(),controls=controls)
        raise
    finally:
        write_json(output/"status.json",status)
        for hook in hooks:hook.remove()


if __name__=="__main__":
    main()
