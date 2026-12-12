"""Pinned CPU snapshots for partially evaluated Huginn token chains."""
from time import perf_counter
import torch


def pinned(t):
    return torch.empty_like(t,device="cpu",pin_memory=True)


class Private:
    """Gather exactly W positions per slot. H2D and scatter both cost time."""
    def __init__(self,e,slots,w):
        a=e.att
        p=torch.tensor([s*e.tail+j for s in slots for j in range(w)],device="cuda")
        kv=(torch.arange(132,device="cuda")[:,None]*a.slots+p[None,:]).flatten()
        self._allocate(e,p,kv)

    def _allocate(self,e,p,kv):
        self.parts=[]
        for original,index in zip([*e.att.private,e.embeds,e.states],[kv,kv,p,p]):
            if not len(index):
                continue
            staging=original.new_empty((len(index),*original.shape[1:]))
            self.parts.append((original,index,staging,pinned(staging)))

    def size(self):
        return sum(cpu.nbytes for _,_,_,cpu in self.parts)

    def save(self):
        for original,index,staging,cpu in self.parts:
            torch.index_select(original,0,index,out=staging)
            cpu.copy_(staging,non_blocking=True)

    def restore(self):
        for original,index,staging,cpu in self.parts:
            staging.copy_(cpu,non_blocking=True)
            original.index_copy_(0,index,staging)

    def clear(self):
        for original,index,staging,cpu in self.parts:
            staging.fill_(float("nan"))
            original.index_fill_(0,index,float("nan"))


class Live(Private):
    """Only transfer reachable elements. No unwritten speculative KV or padding."""
    def __init__(self,e,requests):
        states=[]
        kv=[]
        for r in requests:
            base=r.idx*e.tail
            count=len(r.outputs)
            # Every committed output consumes one complete input position.
            for layer in range(132):
                kv.extend(layer*e.att.slots+base+j for j in range(count))
            for j,d in enumerate(r.depths()):
                if d:
                    row=base+count+j
                    states.append(row)
                    # Current coda is always recomputed for the selected
                    # causal prefix, so tentative coda KV need not survive.
                    kv.extend(layer*e.att.slots+row for layer in range(2+32*d))
        p=torch.tensor(states,dtype=torch.long,device="cuda")
        h=torch.tensor(kv,dtype=torch.long,device="cuda")
        self._allocate(e,p,h)


class Snapshot:
    def __init__(self,e,m,w):
        assert 0<m<=e.n and w<=e.tail
        assert list(e.owners)==list(range(e.n))
        self.m=m
        self.cold=Private(e,range(m),w)
        self.hot=Private(e,range(m,e.n),w) if m<e.n else None
        self.prefix=[(x[:132*m],pinned(x[:132*m])) for x in e.att.prefix]
        self.total=sum(c.nbytes for _,c in self.prefix)
        self.bytes=dict(history=self.total,private=self.cold.size(),
                        band=self.total//(m*132)*32)
        self.stream=torch.cuda.Stream()

    def freeze(self):
        if self.hot:
            self.hot.save()
        torch.cuda.synchronize()
        start=perf_counter()
        self.cold.save()
        for gpu,cpu in self.prefix:
            cpu.copy_(gpu,non_blocking=True)
        torch.cuda.synchronize()
        return 1000*(perf_counter()-start)

    def reset(self,e):
        # All mutable positions, including padding and poisoned stale KV.
        # The resident prefix itself is immutable.
        for x in [*e.att.private,e.embeds,e.states]:
            x.fill_(float("nan"))
        self.cold.clear()
        for gpu,cpu in self.prefix:
            gpu.fill_(float("nan"))
        if self.hot:
            self.hot.restore()
        torch.cuda.synchronize()

    def check(self):
        # Outside timing. Compare every history element, not just the logits.
        for gpu,cpu in self.prefix:
            for start in range(0,len(gpu),32):
                assert torch.equal(gpu[start:start+32],cpu[start:start+32].cuda())

    def send(self,i,first,stop):
        key=slice(132*i+first,132*i+stop)
        for gpu,cpu in self.prefix:
            gpu[key].copy_(cpu[key],non_blocking=True)


class Transfer:
    def __init__(self,s):
        self.s=s
        self.start,self.common,*self.progress=[torch.cuda.Event(enable_timing=True)
                                                for _ in range(2+4*s.m)]
        self.seen=0

    def begin(self,seq):
        assert len(seq)==len(self.progress)
        self.start.record()
        with torch.cuda.stream(self.s.stream):
            self.s.stream.wait_event(self.start)
            self.s.cold.restore()
            for i in range(self.s.m):
                self.s.send(i,0,2)
                self.s.send(i,130,132)
            self.common.record()
            for event,(i,d) in zip(self.progress,seq,strict=True):
                self.s.send(i,2+32*d,2+32*(d+1))
                event.record()

    def completed(self):
        while self.seen<len(self.progress) and self.progress[self.seen].query():
            self.seen+=1
        return self.seen

    def wait(self,j):
        self.progress[j].synchronize()

    def times(self):
        return [round(self.start.elapsed_time(ev),4) for ev in [self.common,*self.progress]]
