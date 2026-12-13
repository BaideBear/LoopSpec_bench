"""Six equivalent recovery paths, full Huginn histories. n33 only."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter,sleep
import json
import sys
import numpy as np
import torch
import triton

from bench.huginn_state import state_bank
from document_engine import load_model
from eot_inputs import HERE,model,digest
from folded_bench import frozen
from folded_kv import project
from wire_api import KV_SHAPE,X_SHAPE,INDEX,Wire
from wire_inputs import batch


MODES=("kv","exp","delta","x","xe","xd")
FILES=("wire.cu","wire_build.sh","wire_api.py","wire_bench.py","wire_inputs.py","eot_inputs.py",
       "folded_bench.py","folded_kv.py","document_engine.py","rank_codec.py")


def event():
    return torch.cuda.Event(enable_timing=True)


def references(history,cache,band):
    x=torch.stack([history[k%4][8*band+k//4] for k in range(32)]).contiguous()
    kv=torch.stack([torch.stack([buf[2+32*band+k][0] for k in range(32)])
                    for buf in (cache.key_cache,cache.value_cache)]).contiguous()
    assert tuple(kv.shape)==KV_SHAPE and tuple(x.shape)==X_SHAPE
    assert torch.isfinite(kv).all() and torch.isfinite(x).all()
    return kv,x


def diff(a,b):
    assert a.dtype==b.dtype==torch.bfloat16 and a.shape==b.shape
    return int(torch.count_nonzero(a.view(torch.int16)!=b.view(torch.int16)).item())


class Bench:
    def __init__(self,m):
        self.m=m
        self.freq=m.freqs_cis[:,:1024].contiguous()
        self.work=Wire()
        self.kv=torch.empty(KV_SHAPE,device="cuda",dtype=torch.bfloat16)
        self.x=torch.empty(X_SHAPE,device="cuda",dtype=torch.bfloat16)
        self.upload=torch.cuda.Stream()
        self.dma=[event() for _ in range(32)]
        self.start,self.first,self.stop,self.packed=event(),event(),event(),event()
        self.hosts={}

    def checkpoint(self,name,src,rep):
        kv=not name.startswith("x")
        raw=name in ("kv","x")
        p=1024 if kv else 512
        work=self.work
        if name not in self.hosts:
            self.hosts[name]=torch.empty(src.nbytes if raw else p*(3*337920+4*(INDEX+1)),
                                         dtype=torch.uint8,pin_memory=True)
        host=self.hosts[name]
        torch.cuda.current_stream().synchronize()
        a=perf_counter()
        self.start.record()
        if raw:
            data=src.view(torch.uint8).reshape(-1)
            edges=list(range(0,src.nbytes+1,src.nbytes//32))
        else:
            work.encode(src,kv,name in ("delta","xd"))
        self.packed.record()
        if not raw:
            edges,starts,h=work.layout(kv)
            data=work.buffer[:edges[-1]]
        host=host[:len(data)]
        host.copy_(data,non_blocking=True)
        self.stop.record()
        self.stop.synchronize()
        ms=1e3*(perf_counter()-a)
        info=dict(rep=rep,mode=name,bytes=edges[-1],encode_ms=self.start.elapsed_time(self.packed),
                  ms=ms,gpu_ms=self.start.elapsed_time(self.stop))
        if not raw:
            masks=(h[:,0]>>8)&255
            widths=(h[:,0]>>16)&255
            info.update(packets=p,ranks=int((masks==3).sum()),directory=4*p*(INDEX+1),
                        exceptions=int(h[:,1].sum()),widths=dict(Counter(map(int,widths))))
        return (host,edges),info

    def linear(self,i):
        project(self.m.transformer.core_block[i%4].attn,self.x[i:i+1],self.freq,self.kv,i,False)

    def compute(self,name,host):
        # Warm validation and separate GPU-only timing. Wire input is
        # already available at the start of this interval.
        if name=="kv":
            return 0.
        if name=="x":
            self.x.view(torch.uint8).reshape(-1).copy_(host,non_blocking=True)
        else:
            self.work.buffer[:len(host)].copy_(host,non_blocking=True)
        self.start.record()
        if name!="x":
            hidden=name.startswith("x")
            self.work.decode(self.x if hidden else self.kv,not hidden)
        if name.startswith("x"):
            for i in range(32):
                self.linear(i)
        self.stop.record()
        self.stop.synchronize()
        return self.start.elapsed_time(self.stop)

    def restore(self,name,item,rate):
        host,edges=item
        projected=name.startswith("x")
        raw=name in ("kv","x")
        if raw:
            direct=host.view(torch.bfloat16).view(X_SHAPE if projected else KV_SHAPE)
        p=16 if projected else 32
        work=self.work
        read=torch.cuda.current_stream()
        # The next copy of the compressed staging area cannot start until
        # the previous invocation has published its last write.
        self.start.record()
        self.upload.wait_event(self.start)
        origin=perf_counter()
        due=0.
        stamps=[]
        for i in range(32):
            a,b=edges[i:i+2]
            with torch.cuda.stream(self.upload):
                t=perf_counter()
                while t<due:
                    sleep(due-t)
                    t=perf_counter()
                if name=="kv":
                    for part in (0,1):
                        self.kv[part,i].copy_(direct[part,i],non_blocking=True)
                elif name=="x":
                    self.x[i].copy_(direct[i],non_blocking=True)
                else:
                    work.buffer[a:b].copy_(host[a:b],non_blocking=True)
                self.dma[i].record()
            stamps.append(1e3*(t-origin))
            if rate:
                due=t+(b-a)/(rate*1e9)
            read.wait_event(self.dma[i])
            if not raw:
                work.decode(self.x if projected else self.kv,not projected,p*i,p)
            if name=="x":
                self.linear(i)
            if raw and i==0:
                self.first.record()
            if not raw and i%8==7:
                block=i//8
                if projected:
                    for k in range(block,32,4):
                        self.linear(k)
                        if k==0:
                            self.first.record()
                elif i==7:
                    self.first.record()
        self.stop.record()
        self.stop.synchronize()
        wall=1e3*(perf_counter()-origin)
        return dict(mode=name,rate=rate,host_ms=wall,issue=stamps,first=self.start.elapsed_time(self.first),
                    dma_ms=self.start.elapsed_time(self.dma[-1]),ms=self.start.elapsed_time(self.stop))

def packets(folder,tag,name,src,item):
    # Keep one original packet on n33 for an independent CPU check.
    kv=not name.startswith("x")
    p=1024 if kv else 512
    idx=(47*tag+3)%(p-1)
    host=item[0].numpy()
    starts=host[:4*p].view("<i4")
    packet=host[starts[idx]:starts[idx+1]]
    block,window=divmod(idx//(2 if kv else 1),128)
    token=8*window
    if kv:
        v=src[idx%2,block::4,:,token:token+8,:].transpose(1,2).contiguous().reshape(8,8,5280)
    else:
        v=src[block::4,token:token+8]
    filename=f"{tag}_{name}.npy"
    np.save(folder/filename,v.view(torch.int16).cpu().numpy().view(np.uint16),allow_pickle=False)
    return dict(packet=idx,file=filename,sha256=sha256(packet).hexdigest(),size=len(packet))


def schedule(tag):
    # Six rotations at both rates. Interleave rate order and reflect
    # consecutive rotations so that each method visits each rank.
    for rep in range(6):
        off=(tag+rep)%6
        order=MODES[off:]+MODES[:off]
        for rate in (0,20)[::1-2*((tag+rep)%2)]:
            for name in order[::1 if rate==0 else -1]:
                yield rep,rate,name


def band(bench,folder,tag,kv,x):
    artifacts={}
    saves=[]
    checks={}
    for rep in (-1,0,1):
        for name in MODES[::1 if rep<1 else -1]:
            src=x if name.startswith("x") else kv
            item,meta=bench.checkpoint(name,src,rep)
            if rep>=0:
                saves.append(meta)
            if name in artifacts:
                assert item[1]==artifacts[name][1]
            artifacts[name]=item
    for name,item in artifacts.items():
        c=dict(edges=item[1])
        if name not in ("kv","x"):
            c["example"]=packets(folder,tag,name,x if name.startswith("x") else kv,item)
        bench.kv.fill_(float("nan"))
        bench.x.fill_(float("nan"))
        bench.work.buffer.fill_(0)
        times=[]
        for j in range(4):
            ms=bench.compute(name,item[0])
            if j:
                times.append(ms)
        c["compute_ms"]=times
        if name!="kv":
            assert diff(bench.kv,kv)==0
        c["bad"]=[]
        for rate in (0,20):
            bench.kv.fill_(float("nan"))
            bench.x.fill_(float("nan"))
            bench.work.buffer.fill_(0)
            bench.restore(name,item,rate)
            bad=[diff(bench.kv,kv),diff(bench.x,x) if name.startswith("x") else 0]
            assert bad==[0,0],(tag,name,rate,bad)
            c["bad"].append(bad)
        checks[name]=c
    series=[]
    for rep,rate,name in schedule(tag):
        series.append(bench.restore(name,artifacts[name],rate)|dict(rep=rep))
    print("band",tag,[checks[k]["edges"][-1] for k in MODES])
    return dict(tag=tag,saves=saves,checks=checks,series=series)


@torch.inference_mode()
def main(target,folder):
    assert not target.exists()
    folder.mkdir()
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    manifest=json.loads((model()/"benchmark_manifest.json").read_text())
    assert manifest["manifest_sha256"]==meta["model_manifest_sha256"] and manifest["weights_verified"]
    m=load_model(model())
    bank=state_bank(2048,5280,m.config.init_values["std"],m.emb_scale,meta["seed"],"cuda",m.dtype)
    b=batch(100)
    bench=Bench(m)
    d=dict(status="running",model=manifest["manifest_sha256"],batch=100,torch=torch.__version__,
       triton=triton.__version__,device=torch.cuda.get_device_name(),ids=b.ids,inputs=b.fingerprints(),
       sources={f:digest(HERE/f) for f in FILES},bands=[],scratch=bench.work.buffer.nbytes,
       aux=bench.work.workspace.nbytes,staging=bench.x.nbytes)
    for j,tokens in enumerate(b.docs):
        history,cache=frozen(m,bank[:,:1024],tokens)
        for t in range(4):
            result=band(bench,folder,4*j+t,*references(history,cache,t))
            d["bands"].append(result)
            target.write_text(json.dumps(d,separators=(",",":"))+"\n")
        del history,cache
    d.update(status="ok",peak=torch.cuda.max_memory_allocated())
    target.write_text(json.dumps(d,separators=(",",":"))+"\n")


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main(Path(sys.argv[1]),Path(sys.argv[2]))
