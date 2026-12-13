"""Change only the 32 recurrent prefix planes while a private chain advances."""
import torch
from relay_memory import RelayPool
from traffic_memory import snapshot


class WindowPool(RelayPool):
    def reset(self):
        super().reset()
        self.e.window=None
        self.turns=[]
        self.active=False

    def stage(self,j,r):
        # Unmodified legacy arm, fixed final 34. It will still pay for
        # the two prelude planes when it is admitted to a complete slot.
        self.active=False
        self.e.window=3
        super().stage(j,r)

    def available(self):
        if self.active:
            return self.in_buffer is not None and self.turns[-1][-1].query()
        return super().available()

    def load_band(self,j,r,first):
        e=self.e
        assert r.idx==e.n and (self.in_buffer is None if first else self.in_buffer==j)
        d=r.depths()[0]
        assert first or d!=e.window
        begin=torch.cuda.Event(enable_timing=True)
        ready=torch.cuda.Event(enable_timing=True)
        bank,b=self.history(j)
        offset=132*b
        n=32*self.bpb
        # Reader of previous wave has returned via the synchronized head.
        # All window mutation, displacement and promotion use this stream.
        with torch.cuda.stream(self.load):
            begin.record()
            if first:
                n+=snapshot(self.seeds[j],e,r,self.rx,False)+4*self.bpb
            for gpu,host in zip(e.att.storage,bank,strict=True):
                dst=gpu[132*e.n:]
                if first:
                    dst[32:34].copy_(host[offset+130:offset+132],non_blocking=True)
                    dst[34:].copy_(host[offset:offset+2],non_blocking=True)
                start=offset+2+32*d
                dst[:32].copy_(host[start:start+32],non_blocking=True)
            ready.record()
        self.turns.append((j,d,first,n,begin,ready))
        self.in_buffer=j
        self.active=True
        e.window=d

    def evict(self,j,r):
        # A pending load is ordered before this readback, even if the
        # scheduler changed its mind while the transfer was in flight.
        assert self.active and self.in_buffer==j and r.idx==self.e.n
        assert r.path and r.sent and j not in self.dirty
        begin=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.load):
            begin.record()
            n=snapshot(self.dynamic[j],self.e,r,self.tx,True)
            end.record()
        self.dirty.add(j)
        self.evictions.append((j,n,begin,end))
        self.in_buffer=None

    def admit(self,i,a,j,r,order):
        if not self.active:
            return super().admit(i,a,j,r,order)
        e=self.e
        assert self.in_buffer==j and r.idx==i and self.masks()[i]==15
        assert sorted(order)==list(range(4))
        d=e.window
        start,end=self.pairs[len(self.log)]
        src=e.n*e.tail
        dst=i*e.tail
        with torch.cuda.stream(self.load):
            start.record()
            for gpu in e.att.storage:
                win=gpu[132*e.n:]
                block=gpu[132*i:132*(i+1)]
                block[:2].copy_(win[34:],non_blocking=True)
                block[130:].copy_(win[32:34],non_blocking=True)
                block[2+32*d:34+32*d].copy_(win[:32],non_blocking=True)
            for tensor in e.att.private:
                view=tensor.view(132,e.att.slots,55,96)
                view[:,dst:dst+e.tail].copy_(view[:,src:src+e.tail],non_blocking=True)
            for tensor in (e.embeds,e.states):
                tensor[dst:dst+e.tail].copy_(tensor[src:src+e.tail],non_blocking=True)
            end.record()
        self.handoff.append((i,j,36*self.bpb+133*e.tail*21120,d))
        self.log.append((i,a,j,-1,False,0,0,start,end))
        self.issued[i]=[(d,end)]
        for k in order:
            if k!=d:
                ev=self.move(i,a,j,k,None,None,False,False)
                self.issued[i].append((k,ev))
        self.in_buffer=None

    def extra(self):
        return dict(**super().extra(),bands=[
            [j,d,first,n,self.start.elapsed_time(a),self.start.elapsed_time(b)]
            for j,d,first,n,a,b in self.turns])
