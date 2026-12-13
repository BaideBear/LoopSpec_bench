"""Isolate one 8-loop restoration on three real Huginn histories. No generated-token claims."""
from pathlib import Path
import json
import sys

import torch
import triton
from bench.depth_probe import DenseTargetCache
from bench.huginn_state import state_bank
from scripts.probe_huginn_trajectory import check_cache
from document_engine import load_model
from eot_inputs import HERE,model,digest,inputs
from folded_kv import project


def frozen(m,bank,tokens):
    cache=DenseTargetCache()
    captured=[[] for _ in range(4)]
    def tap(i):
        def save(module,args):
            assert args[0].shape==(1,1024,5280) and args[0].dtype==torch.bfloat16
            captured[i].append(args[0][0].clone())
        return save
    handles=[b.attn.Wqkv.register_forward_pre_hook(tap(i)) for i,b in enumerate(m.transformer.core_block)]
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            m(input_ids=torch.tensor([tokens],device="cuda"),num_steps=32,use_cache=True,
              past_key_values=cache,input_states=bank.clone(),cache_position=torch.arange(1024,device="cuda"))
    finally:
        for h in handles:
            h.remove()
    check_cache(cache,1024,set(range(130))|{-1,-2})
    assert list(map(len,captured))==[32]*4
    return captured,cache


def pin(t):
    buf=torch.empty(t.shape,dtype=t.dtype,device="cpu",pin_memory=True)
    buf.copy_(t)
    return buf


def check(out,ref):
    # Compare 16-bit words, including sign bits of zero. NaNs are invalid.
    bits=[]
    for a,b in zip(out,ref,strict=True):
        diff=a.view(torch.int16)!=b.view(torch.int16)
        bits.append(diff.reshape(32,-1).sum(dim=1).tolist())
    return bits


MODES={"copy":0,"full":1,"single":1,"pair":2,"four":4,"eight":8}


def band(m,captured,cache,start):
    # A single contiguous host tensor per group of recurrent calls.
    # No reuse of results across timing repetitions.
    blocks=m.transformer.core_block
    x=torch.stack([torch.stack(v[start:start+8]) for v in captured])
    ref=torch.stack([torch.stack([buf[2+4*start+i][0] for i in range(32)])
                     for buf in (cache.key_cache,cache.value_cache)])
    assert ref.shape==(2,32,55,1024,96) and ref.dtype==x.dtype==torch.bfloat16
    assert torch.isfinite(ref).all() and torch.isfinite(x).all()
    hx,hr=pin(x),pin(ref)
    tmp=torch.empty_like(x)
    out=torch.empty_like(ref)
    freq=m.freqs_cis[:,:1024].contiguous()
    stream=torch.cuda.current_stream()
    upload=torch.cuda.Stream()
    def load(mode):
        if mode=="copy":
            out.copy_(hr,non_blocking=True)
            return
        width=MODES[mode]
        # The next host copy runs concurrently with projection and
        # rotary writes. Every chunk has a private slice until finished.
        for i,block in enumerate(blocks):
            for k in range(0,8,width):
                view=tmp[i,k:k+width]
                with torch.cuda.stream(upload):
                    view.copy_(hx[i,k:k+width],non_blocking=True)
                    ready=upload.record_event()
                stream.wait_event(ready)
                project(block.attn,view,freq,out,i+4*k,mode=="full")
    mismatches={}
    for name in MODES:
        out.fill_(float("nan"))
        tmp.fill_(float("nan"))
        upload.wait_stream(stream)
        load(name)
        assert torch.isfinite(out).all()
        delta=check(out,ref)
        if name in ("copy","full"):
            assert sum(map(sum,delta))==0,(name,[sum(v) for v in delta])
        mismatches[name]=delta
        print(start,name,[sum(s) for s in delta])
    # At most one measured restoration in flight. No idle sleeps.
    series=[]
    for r in range(6):
        modes=list(MODES)
        modes=modes[r:]+modes[:r]
        for name in modes:
            first,last=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            first.record()
            upload.wait_event(first)
            load(name)
            last.record()
            last.synchronize()
            series.append([r,name,first.elapsed_time(last)])
    return dict(start=start,bytes=dict(direct=ref.nbytes,project=x.nbytes),
                mismatches=mismatches,series=series)


@torch.inference_mode()
def main(target):
    assert not target.exists()
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    manifest=json.loads((model()/"benchmark_manifest.json").read_text())
    assert manifest["manifest_sha256"]==meta["model_manifest_sha256"] and manifest["weights_verified"]
    m=load_model(model())
    bank=state_bank(2048,5280,m.config.init_values["std"],m.emb_scale,meta["seed"],"cuda",m.dtype)
    b,_=inputs(96)
    d=dict(model=meta["model_manifest_sha256"],batch=96,torch=torch.__version__,triton=triton.__version__,
           gpu=torch.cuda.get_device_name(),modes=MODES,examples=[],
           files={f:digest(HERE/f) for f in ("folded_kv.py","folded_bench.py","eot_inputs.py","document_engine.py")})
    for j in range(3):
        history,cache=frozen(m,bank[:,:1024],b.docs[j])
        rows=[band(m,history,cache,t) for t in (0,8,16,24)]
        d["examples"].append(dict(id=b.ids[j],input=b.fingerprints()[j],rows=rows))
        del history,cache
    d.update(peak=torch.cuda.max_memory_allocated(),status="ok")
    target.write_text(json.dumps(d,indent=2)+"\n")


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main(Path(sys.argv[1]))
