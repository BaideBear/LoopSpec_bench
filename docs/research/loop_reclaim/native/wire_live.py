"""Use the native EOS harness and independently decode indexed packets in live KV frames."""
from ctypes import c_int,c_void_p
from pathlib import Path
import sys
import torch

from eot_inputs import HERE,digest
from eot_runtime import serve
from folded_kv import project
from frontier_memory import pinned
from pool_policy import frame
from weave_device import Restores,check
from wire_api import Wire,stream,KV_SHAPE
from wire_inputs import batch
from wire_policy import config,layout

EXTRA=("wire_live.py","wire.cu","wire_frames.cu","wire_frame_build.sh","wire_api.py",
       "wire_inputs.py","wire_policy.py","rank_codec.py")


class Codec(Wire):
    def __init__(self):
        super().__init__("wire_frames.so")
        from ctypes import CDLL
        self.frames=CDLL(str(Path("wire_frames.so").resolve())).decode_frames
        self.frames.argtypes=[c_void_p,c_void_p,c_void_p,c_int,c_int,c_void_p]
        self.host={}

    def write(self,dst,first,count):
        k,v=dst
        assert all(tuple(t.shape)==KV_SHAPE[1:] and t.is_contiguous() and t.is_cuda and
                   t.dtype==torch.bfloat16 for t in (k,v))
        assert 0<=first<first+count<=1024
        rc=self.frames(self.buffer.data_ptr(),k.data_ptr(),v.data_ptr(),first,count,stream())
        if rc:
            raise RuntimeError(("frame",rc))

    def snapshot(self,e,stage,hosts,streams,group,seed):
        # Test four packed sources against the exact original tensors.
        # Materializing every representation is only a timing fixture.
        bad=check(e,stage)
        act=pinned(stage)
        act.copy_(stage,non_blocking=True)
        banks=[]
        raw=stage.new_empty(KV_SHAPE)
        tmp=stage.new_empty(stage.shape[2:])
        for i in range(8):
            j=group*8+i
            for d in range(4):
                off=132*i+2+32*d
                dst=[v[off:off+32] for v in e.att.prefix]
                for t,q in zip(raw,dst,strict=True):
                    t.copy_(q)
                for mode in ("exp","xe","delta","xd"):
                    kv=not mode.startswith("x")
                    src=raw if kv else stage[i,d]
                    self.encode(src,kv,mode in ("delta","xd"))
                    edges,_,h=self.layout(kv)
                    buf=pinned(self.buffer[:edges[-1]])
                    buf.copy_(self.buffer[:edges[-1]],non_blocking=True)
                    self.host[j,d,mode]=buf,edges
                    out=raw if kv else tmp
                    out.fill_(float("nan"))
                    if kv:
                        self.write(out,0,1024)
                        errors=sum(torch.count_nonzero(a.view(torch.int16)!=b.view(torch.int16))
                                   for a,b in zip(out,dst,strict=True))
                    else:
                        self.decode(out,False)
                        errors=torch.count_nonzero(out.view(torch.int16)!=src.view(torch.int16))
                    wrong=int(errors.item())
                    assert wrong==0
                    banks.append([j,d,mode,len(buf),int((((h[:,0]>>8)&255)==3).sum()),wrong])
        torch.cuda.synchronize()
        return act,dict(group=group,bad=bad,banks=banks,scratch=self.buffer.nbytes,aux=self.workspace.nbytes)


class Live(Restores):
    def bind(self,paths,mode,seed,act):
        sources=layout(mode,paths,seed)
        self.source={}
        self.encoded={}
        for j in range(8,len(paths)):
            g,row=divmod(j,8)
            for d,name in enumerate(sources[j]):
                if name=="kv":
                    off=132*row+2+32*d
                    self.source[j,d]=tuple(buf[off:off+32] for buf in self.banks[g])
                elif name=="x":
                    self.source[j,d]=(act[g][row,d],)
                else:
                    self.encoded[j,d]=(name,*self.codec.host[j,d,name])
        return sources

    @torch.inference_mode()
    def submit(self,j,d,slot,arg):
        if d<0 or (j,d) not in self.encoded:
            return super().submit(j,d,slot,arg)
        name,src,edges=self.encoded[j,d]
        proj=name.startswith("x")
        start,end=self.pairs[len(self.log)]
        off=frame(slot)
        dst=[x[off:off+32] for x in self.e.att.prefix]
        with torch.cuda.stream(self.load):
            start.record()
            for i in range(32):
                a,b=edges[i:i+2]
                self.codec.buffer[a:b].copy_(src[a:b],non_blocking=True)
                self.ready_layer[i].record()
                with torch.cuda.stream(self.save):
                    self.save.wait_event(self.ready_layer[i])
                    if proj:
                        self.codec.decode(self.stage,False,16*i,16)
                        if i%8==7:
                            for k in range(i//8,32,4):
                                project(self.e.tr.core_block[k%4].attn,self.stage[k:k+1],
                                        self.freq,dst,k,False)
                    else:
                        self.codec.write(dst,32*i,32)
            # A subsequent transfer may reuse the byte buffer only
            # after the entire previous projected or direct write.
            self.load.wait_stream(self.save)
            end.record()
        self.log.append((j,d,slot,len(src),start,end))
        arg.publish(end)
        return len(src)


def measure(e,tx,rs,cfg,key,timeline,act):
    mode,rate=key.split(".")
    tx.rate=int(rate)
    bits=tx.bind([r.depths() for r in rs],mode,cfg["seed"],act)
    torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated()
    r=serve(e,tx,rs,cfg,"blind9",timeline)
    r.update(policy=mode,rate=tx.rate,formats=bits,before=before,peak=torch.cuda.max_memory_allocated(),
             issues=[[(t-r["origin"])*1000 for t in entry[:3]]+[entry[3]] for entry in tx.feed.log])
    assert len(r["issues"])==len(r["transfers"])==5*(len(rs)-8) and not r["reloads"]
    return r


def execute(target,n,rep):
    import weave_bench as harness
    base=harness.sources
    harness.sources=lambda:base()|{f:digest(HERE/f) for f in EXTRA}
    harness.batch=lambda i:(batch(i),None)
    harness.cfg_for=lambda i,rate:config(i,rep)
    harness.Restores=Live
    harness.measure=measure
    with torch.cuda.stream(torch.cuda.Stream()):
        Live.codec=Codec()
        harness.checkpoint=Live.codec.snapshot
        harness.bench(target,n,20)


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
