"""Capture projection inputs on n33. Use exactly one host source per band in a timed run."""
from time import perf_counter
import torch

from folded_kv import project
from frontier_memory import pinned
from pool_policy import frame
from pace_bench import PacedPool
from rotation_bench import replace
from weave_policy import BYTES,MODES,choose,masks


def capture(e,b):
    # Eight unrelated histories, 128 physical recurrence instances each.
    stage=e.att.prefix[0].new_empty((8,4,32,1024,5280))
    counts=[0]*4
    def hook(i):
        def save(block,args):
            doc,loop=divmod(counts[i],32)
            assert args[0].shape==(1,1024,5280) and args[0].dtype==torch.bfloat16
            stage[doc,loop//8,4*(loop%8)+i].copy_(args[0][0])
            counts[i]+=1
        return save
    hooks=[x.attn.Wqkv.register_forward_pre_hook(hook(i)) for i,x in enumerate(e.tr.core_block)]
    torch.cuda.synchronize()
    t=perf_counter()
    try:
        replace(e,b,8)
        torch.cuda.synchronize()
    finally:
        for h in hooks:
            h.remove()
    assert counts==[256]*4
    return stage,(perf_counter()-t)*1000


def check(e,stage):
    freq=e.m.freqs_cis[:,:1024].contiguous()
    tmp=stage.new_empty((2,32,55,1024,96))
    failures=[]
    for i in range(8):
        for d in range(4):
            tmp.fill_(float("nan"))
            for a in range(32):
                project(e.tr.core_block[a%4].attn,stage[i,d,a:a+1],freq,tmp,a,False)
            off=132*i+2+32*d
            for gpu,v in zip(e.att.prefix,tmp,strict=True):
                ref=gpu[off:off+32]
                failures.append(torch.count_nonzero(ref.view(torch.int16)!=v.view(torch.int16)))
    bad=torch.stack(failures).tolist()
    assert not any(bad),bad
    return bad


def checkpoint(e,stage,hosts,streams,batch,seed):
    # Only measure the immutable recurrent payload here. These same
    # two host banks are reused as fixtures across counterbalanced runs.
    # Verify every depth before copying. No online access to inactive forms.
    bad=check(e,stage)
    act=pinned(stage)
    t0=perf_counter()
    act.copy_(stage,non_blocking=True)
    torch.cuda.synchronize()
    prep=(perf_counter()-t0)*1000
    paths=[r.depths() for r in streams]
    rows=[]
    order=list(MODES)
    shift=(batch*3)%len(order)
    order=order[shift:]+order[:shift]
    for rep in range(2):
        for name in order[::1-2*rep]:
            t=perf_counter()
            bits=choose(name,paths,seed+batch*8)
            size=0
            for i in range(8):
                for d in range(4):
                    if d in bits[i]:
                        act[i,d].copy_(stage[i,d],non_blocking=True)
                        size+=stage[i,d].nbytes
                    else:
                        off=132*i+2+32*d
                        for buf,gpu in zip(hosts,e.att.prefix,strict=True):
                            buf[off:off+32].copy_(gpu[off:off+32],non_blocking=True)
                            size+=gpu[off:off+32].nbytes
            torch.cuda.synchronize()
            rows.append([rep,name,(perf_counter()-t)*1000,size])
    return act,dict(group=batch,activation_bytes=stage.nbytes,prep_ms=prep,save=rows,bad=bad)


class Restores(PacedPool):
    def workspace(self):
        self.stage=self.e.att.prefix[0].new_empty((32,1024,5280))
        self.freq=self.e.m.freqs_cis[:,:1024].contiguous()
        self.ready_layer=[torch.cuda.Event() for _ in range(32)]
        assert self.stage.nbytes==BYTES//2

    def select(self,mode,initial,seed,activations):
        chosen=masks(mode,initial,seed)
        self.source={}
        for j in range(8,len(initial)):
            group,row=divmod(j,8)
            for d in range(4):
                if d in chosen[j]:
                    self.source[j,d]=(activations[group][row,d],)
                else:
                    start=132*row+2+32*d
                    self.source[j,d]=tuple(buf[start:start+32] for buf in self.banks[group])
        # Source choices cannot be revised after the job joins the queue.
        return chosen

    @torch.inference_mode()
    def submit(self,j,d,slot,arg):
        if d<0:
            return super().submit(j,d,slot,arg)
        start,end=self.pairs[len(self.log)]
        off=frame(slot)
        dst=[x[off:off+32] for x in self.e.att.prefix]
        src=self.source[j,d]
        size=sum(t.nbytes for t in src)
        with torch.cuda.stream(self.load):
            start.record()
            if len(src)==2:
                assert size==BYTES
                for gpu,cpu in zip(dst,src,strict=True):
                    gpu.copy_(cpu,non_blocking=True)
            else:
                assert len(src)==1 and size*2==BYTES
                for k in range(32):
                    self.stage[k].copy_(src[0][k],non_blocking=True)
                    self.ready_layer[k].record()
                    with torch.cuda.stream(self.save):
                        self.save.wait_event(self.ready_layer[k])
                        project(self.e.tr.core_block[k%4].attn,self.stage[k:k+1],
                                self.freq,dst,k,False)
                # Publish only after the actual KV writes, not when the
                # hidden data finishes copying. Serializes staging reuse.
                self.load.wait_stream(self.save)
            end.record()
        self.log.append((j,d,slot,size,start,end))
        arg.publish(end)
        return size


def measure(e,tx,rs,cfg,key,timeline,activations):
    from eot_runtime import serve
    mode,rate=key.split(".")
    tx.rate=int(rate)
    bits=tx.select(mode,[r.depths() for r in rs],cfg["seed"],activations)
    torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated()
    row=serve(e,tx,rs,cfg,"blind9",timeline)
    row.update(policy=mode,rate=tx.rate,masks=bits,before=before,peak=torch.cuda.max_memory_allocated(),
               issues=[[(t-row["origin"])*1000 for t in entry[:3]]+[entry[3]] for entry in tx.feed.log])
    assert len(row["issues"])==len(row["transfers"]) and not row["reloads"]
    assert len(row["transfers"])==5*(len(rs)-8)
    return row
