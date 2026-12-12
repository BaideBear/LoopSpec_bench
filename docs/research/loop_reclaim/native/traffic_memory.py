"""A global pool of interchangeable Huginn history slots and host checkpoints."""
import torch
from rotation_memory import Tail,Scratch,bounds
from rotation_bench import restore,clear
from frontier_memory import pinned


def snapshot(tail,e,r,workspace,saving):
    # Logical identity is the owning Tail instance. Reindex the packed
    # positions for the destination slot, preserving length and depths.
    if not saving:
        _,length,ds=tail.meta
        assert (length,ds)==(len(r.outputs),r.depths())
        tail.meta=(r.idx,length,ds)
    return tail.move(e,r,workspace,saving)


class Pool:
    def __init__(self,e,initial,banks,states,original):
        self.e=e
        self.initial=initial
        self.banks=banks
        self.saved_prefix=[pinned(v[:132*initial]) for v in banks[0]]
        self.tx,self.rx=Scratch(e),Scratch(e)
        e.swap_positions=torch.arange(e.att.nreq*e.tail,device="cuda").reshape(e.att.nreq,e.tail)
        e.swap_indices=e.swap_positions[:,:,None]+torch.arange(132,device="cuda")*e.att.slots
        self.seeds=[Tail(self.tx) for r in original]
        self.dynamic=[Tail(self.tx) for r in original]
        for k,tail in enumerate(states):
            clear(e)
            restore(tail)
            for i in range(e.n):
                uid=k*e.n+i
                snapshot(self.seeds[uid],e,original[uid],self.tx,True)
            torch.cuda.synchronize()
        self.save,self.load=torch.cuda.Stream(),torch.cuda.Stream()
        self.start=torch.cuda.Event(enable_timing=True)
        self.pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                    for _ in range(5*512)]
        self.bpb=e.s*21120

    def init(self,rs,cfg):
        self.cap=cfg["cap"]
        self.unbacked=set() if cfg["backed"] else set(range(self.initial))
        self.partial=set()
        self.spilled=set()
        self.dirty=set()
        clear(self.e)
        self.tx.clear()
        self.rx.clear()
        for gpu,cpu in zip(self.e.att.prefix,self.banks[0]):
            gpu.fill_(float("nan"))
            gpu[:132*self.initial].copy_(cpu[:132*self.initial],non_blocking=True)
        for i in range(self.initial):
            snapshot(self.seeds[i],self.e,rs[i],self.rx,False)
        torch.cuda.synchronize()

    def reset(self):
        self.issued=[[] for _ in range(self.cap)]
        self.offered={}
        self.lender={}
        self.log=[]
        self.serial=0
        self.start.record()
        for s in (self.load,self.save):
            s.wait_event(self.start)

    def masks(self):
        return [sum(1<<k for k,ev in ready if ev.query()) if ready else 15 for ready in self.issued]

    def can_offer(self,a):
        return a not in self.unbacked

    def history(self,b):
        if b in self.spilled or b in self.partial:
            return self.saved_prefix,b
        return self.banks[b//self.e.n],b%self.e.n

    def move(self,i,a,b,k,old,new,spill,early):
        self.serial+=1
        release,ready=self.pairs[len(self.log)]
        down=up=0
        with torch.cuda.stream(self.save):
            if k==-1 and old is not None and old.path:
                down=snapshot(self.dynamic[a],self.e,old,self.tx,True)
                self.dirty.add(a)
            if spill:
                for (p,q),(u,v) in zip(bounds(i,k),bounds(a,k),strict=True):
                    for gpu,host in zip(self.e.att.prefix,self.saved_prefix):
                        host[u:v].copy_(gpu[p:q],non_blocking=True)
                    down+=(q-p)*self.bpb
            release.record()
        with torch.cuda.stream(self.load):
            self.load.wait_event(release)
            if k==-1:
                host=self.dynamic[b] if b in self.dirty else self.seeds[b]
                up=snapshot(host,self.e,new,self.rx,False)
            bank,j=self.history(b)
            for (p,q),(u,v) in zip(bounds(i,k),bounds(j,k),strict=True):
                for gpu,host in zip(self.e.att.prefix,bank):
                    gpu[p:q].copy_(host[u:v],non_blocking=True)
                up+=(q-p)*self.bpb
            ready.record()
        self.log.append((i,a,b,k,early,down,up,release,ready))
        return ready

    def offer(self,i,a,b,bands):
        assert self.can_offer(a) and self.masks()[i]==15 and i not in self.offered
        self.offered[i]=(a,b,bands)
        for k in bands:
            self.move(i,a,b,k,None,None,False,True)

    def switch(self,i,a,b,old,new,order,action=None):
        expected=sum(1<<k for k in self.loan) if action in ("return","next") else 15
        assert self.masks()[i]==expected
        assert b not in self.unbacked or (action=="return" and b in self.partial)
        if action=="visit":
            assert i not in self.lender
            self.lender[i]=a
        if action=="next":
            assert i in self.lender
        if action=="return":
            assert self.lender.pop(i)==b
        if action:
            order=self.loan
        u,v,moved=self.offered.pop(i,(a,b,[]))
        assert (u,v)==(a,b)
        spill=a in self.unbacked and bool(old.path)
        gate=self.move(i,a,b,-1,old,new,spill,False)
        self.issued[i]=[(k,gate) for k in moved]
        if action=="return":
            self.issued[i].extend((k,gate) for k in range(4) if k not in self.loan)
        for k in order:
            if k not in moved:
                event=self.move(i,a,b,k,old,new,spill,False)
                self.issued[i].append((k,event))
        if spill and action=="visit":
            # Only the overwritten layers of A have a host copy. If A
            # is evicted in full later, write the entire history then.
            self.partial.add(a)
        else:
            if spill:
                self.spilled.add(a)
            self.unbacked.discard(a)
        if action=="return":
            self.partial.discard(b)

    def promote(self,i,a,b):
        assert self.lender.pop(i)==a and self.masks()[i]==8
        assert self.loan==[3] and a in self.dirty
        # Only the three untouched long-history bands still belong to A.
        # No second snapshot. B now owns the current (dirty) short tail.
        spill=a in self.unbacked
        assert spill==(a in self.partial)
        for k in (2,0,1):
            self.issued[i].append((k,self.move(i,a,b,k,None,None,spill,False)))
        if spill:
            self.partial.remove(a)
            self.unbacked.remove(a)
            self.spilled.add(a)

    def wait(self):
        for *_,ev in self.log:
            if not ev.query():
                ev.synchronize()
                return

    def finish(self):
        assert not self.offered and not self.lender and not self.partial
        self.save.synchronize()
        self.load.synchronize()

    def results(self):
        return [[*x,self.start.elapsed_time(a),self.start.elapsed_time(b)] for *x,a,b in self.log]

    def verify(self,owners):
        # Outside timing. Sample K and V in all 132 layers of every slot
        # against the immutable original, including slots that migrated.
        for i,b in enumerate(owners):
            if b<0:
                continue
            for gpu,host in zip(self.e.att.prefix,self.banks[b//self.e.n]):
                j=b%self.e.n
                expected=host[j*132:(j+1)*132,::9,::127,::17]
                actual=gpu[i*132:(i+1)*132,::9,::127,::17].cpu()
                assert torch.equal(actual,expected)
        for j in self.spilled:
            for copy,host in zip(self.saved_prefix,self.banks[0]):
                assert torch.equal(copy[j*132:(j+1)*132,::9,::127,::17],
                                   host[j*132:(j+1)*132,::9,::127,::17])
