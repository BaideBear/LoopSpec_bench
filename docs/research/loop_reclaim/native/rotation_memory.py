"""Two DMA streams reuse the same physical long-history and tail addresses."""
import torch
from frontier_memory import pinned


class Scratch:
    """One shared GPU packing buffer per direction, sized for one short tail."""
    def __init__(self,e):
        self.kv=[x.new_empty((132*e.tail,55,96)) for x in e.att.private]
        self.pos=[x.new_empty((e.tail,5280)) for x in (e.embeds,e.states)]

    def clear(self):
        for x in self.kv+self.pos:
            x.fill_(float("nan"))


class Tail:
    """Only pinned host storage for an inactive request, no persistent GPU data."""
    def __init__(self,scratch):
        self.buf=[pinned(x) for x in scratch.kv+scratch.pos]
        self.meta=None

    def move(self,e,r,device,saving):
        c=len(r.outputs)
        ds=r.depths()
        assert c+len(ds)<=e.tail
        key=(r.idx,c,ds)
        if saving:
            self.meta=key
        else:
            assert self.meta==key
        indexes=e.swap_indices[r.idx]
        selected=[indexes[:c].flatten()]
        for j,d in enumerate(ds):
            if d:
                selected.append(indexes[c+j,:2+32*d])
        kv=torch.cat(selected)
        p=e.swap_positions[r.idx,c:c+len(selected)-1]
        for values,src,cpu,which in zip([*e.att.private,e.embeds,e.states],
                                       device.kv+device.pos,self.buf,[kv,kv,p,p],strict=True):
            size=which.numel()
            if size:
                block=src[:size]
                if saving:
                    torch.index_select(values,0,which,out=block)
                    cpu[:size].copy_(block,non_blocking=True)
                else:
                    block.copy_(cpu[:size],non_blocking=True)
                    values.index_copy_(0,which,block)
        return (kv.numel()+p.numel())*21120


def bounds(i,band):
    base=132*i
    if band==-1:
        return [(base,base+2),(base+130,base+132)]
    lo=base+2+32*band
    return [(lo,lo+32)]


class Exchange:
    def __init__(self,e,m,rounds,initial,backed=False):
        self.e,self.m,self.rounds=e,m,rounds
        self.initial=initial
        self.backed=backed
        self.readback=[pinned(x) for x in initial[0]]
        self.save,self.load=torch.cuda.Stream(),torch.cuda.Stream()
        e.swap_positions=torch.arange(m*e.tail,device="cuda").reshape(m,e.tail)
        e.swap_indices=e.swap_positions[:,:,None]+torch.arange(132,device="cuda")*e.att.slots
        self.tx,self.rx=Scratch(e),Scratch(e)
        self.priv=[[Tail(self.tx) for _ in range(m)] for _ in range(2)]
        self.bpb=e.s*21120
        # Every recorded interval owns a distinct event until the trial ends.
        self.start=torch.cuda.Event(enable_timing=True)
        self.pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                    for _ in range(5*m*rounds*2)]

    def restore_prefix(self,bank):
        for gpu,cpu in zip(self.e.att.prefix,self.initial[bank]):
            gpu[:132*self.m].copy_(cpu,non_blocking=True)

    def reset(self):
        self.log=[]
        self.offered={}
        self.issued=[[] for _ in range(self.m)]
        self.start.record()
        for s in (self.save,self.load):
            s.wait_event(self.start)

    def send(self,i,t,band,old,new):
        released,ready=self.pairs[len(self.log)]
        down=up=0
        items=bounds(i,band)
        with torch.cuda.stream(self.save):
            if band<0 and old.path:
                down=self.priv[(t-1)%2][i].move(self.e,old,self.tx,True)
            if t==1 and not self.backed:
                for lo,hi in items:
                    for gpu,cpu in zip(self.e.att.prefix,self.readback):
                        cpu[lo:hi].copy_(gpu[lo:hi],non_blocking=True)
                    down+=(hi-lo)*self.bpb
            released.record()
        with torch.cuda.stream(self.load):
            self.load.wait_event(released)
            if band<0:
                up=self.priv[t%2][i].move(self.e,new,self.rx,False)
            history=self.initial[1] if t%2 else (self.initial[0] if self.backed else self.readback)
            for lo,hi in items:
                for gpu,cpu in zip(self.e.att.prefix,history):
                    gpu[lo:hi].copy_(cpu[lo:hi],non_blocking=True)
                up+=(hi-lo)*self.bpb
            ready.record()
        self.log.append((i,t,band,down,up,released,ready))
        if band>=0:
            self.issued[i].append((band,ready))

    def offer(self,i,t,bands):
        # The previous step is synchronized via the readout, and the new
        # step's exact attention plan excludes every one of these bands.
        assert t>1 and i not in self.offered and self.masks()[i]==15
        self.offered[i]=(t,bands)
        for k in bands:
            self.send(i,t,k,None,None)
            # Keep advertised readiness with the old owner until handoff.
            self.issued[i].pop()

    def exchange(self,changes,outgoing,incoming,seq):
        # Old user of each slot has already returned its head to CPU.
        assert all(not self.issued[i] or all(ev.query() for _,ev in self.issued[i])
                   for i,*_ in changes)
        jobs={}
        moved={}
        for (i,t,*_),old,new in zip(changes,outgoing,incoming,strict=True):
            self.issued[i]=[]
            jobs[i]=(t,old,new)
            self.send(i,t,-1,old,new)
            wanted,bands=self.offered.pop(i,(t,[]))
            assert t==wanted
            moved[i]=bands
            # The same H2D stream now ordered all offered bands before
            # the private tail. Expose them only when that tail is ready.
            gate=self.log[-1][-1]
            self.issued[i].extend((k,gate) for k in bands)
        for i,band in seq:
            if band in moved[i]:
                continue
            t,old,new=jobs[i]
            self.send(i,t,band,old,new)

    def masks(self):
        return [sum(1<<d for d,ev in group if ev.query()) if group else 15
                for group in self.issued]

    def wait(self):
        # A copy could have completed since the scheduler last polled.
        for *_,ready in self.log:
            if not ready.query():
                ready.synchronize()
                return

    def finish(self):
        assert not self.offered
        self.save.synchronize()
        self.load.synchronize()

    def results(self):
        assert len(self.log) in (5*self.m,len(self.pairs))
        return [[i,t,band,down,up,round(self.start.elapsed_time(a),4),
                 round(self.start.elapsed_time(b),4)] for i,t,band,down,up,a,b in self.log]

    def verify(self,last_bank=0):
        # Not timed. Validate all D2H history and the final owner of each slot.
        for target,buf,orig in zip(self.e.att.prefix,self.readback,self.initial[last_bank]):
            if not self.backed:
                assert not last_bank and torch.equal(buf,orig)
            for lo in range(0,len(orig),32):
                hi=min(lo+32,len(orig))
                assert torch.equal(target[lo:hi],orig[lo:hi].cuda())
