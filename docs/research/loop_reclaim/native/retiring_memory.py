"""Use A layers 34..65 to host B layers 98..129 before A retires."""
import torch
from traffic_memory import Pool,snapshot


class BorrowPool(Pool):
    def reset(self):
        super().reset()
        self.in_buffer=None
        self.timeline=[]
        self.handoff=[]
        self.recovery=None
        self.repairs=[]

    def stage(self,i,a,j,r):
        e=self.e
        assert self.in_buffer is None and r.idx==e.n and r.depths()[0]==3
        assert len(e.att.prefix[0])==e.n*132+2
        assert self.masks()[i]==15 and self.recovery is None
        self.donor=(i,a)
        ready=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.load):
            e.att.routes[e.n,0].fill_(i)
            n=snapshot(self.seeds[j],e,r,self.rx,False)
            bank,a=self.history(j)
            start=a*132+98
            for gpu,host in zip(e.att.prefix,bank,strict=True):
                gpu[132*i+34:132*i+66].copy_(host[start:start+32],non_blocking=True)
                gpu[e.n*132:].copy_(host[start+32:start+34],non_blocking=True)
            ready.record()
        self.timeline.append((j,n+34*self.bpb,ready))
        self.in_buffer=j

    def available(self):
        return self.in_buffer is not None and self.timeline[-1][2].query()

    def abort(self,i,a,j):
        # The old root mispredicted. A must use band 0 before band 1.
        # The guest has never executed, so no tentative work is visible.
        assert self.donor==(i,a) and self.in_buffer==j and self.recovery is None
        self.in_buffer=None
        self.recovery=self.move(i,a,a,1,None,None,False,False)
        self.repairs.append([i,a,j])

    def fence(self):
        if self.recovery is not None:
            self.recovery.synchronize()
            self.recovery=None

    def admit(self,i,a,j,r,order):
        # Current owner a is finished. Enqueue on the same copy stream
        # as stage(). This also works if the prefetch is still in flight.
        assert self.donor==(i,a) and self.in_buffer==j and r.idx==i and self.masks()[i]==15
        e=self.e
        assert sorted(order)==list(range(4))
        start,end=self.pairs[len(self.log)]
        src=e.n*e.tail
        dst=i*e.tail
        with torch.cuda.stream(self.load):
            start.record()
            bank,x=self.history(j)
            for gpu,host in zip(e.att.prefix,bank,strict=True):
                gpu[i*132:i*132+2].copy_(host[132*x:132*x+2],non_blocking=True)
                gpu[i*132+98:i*132+130].copy_(gpu[i*132+34:i*132+66],non_blocking=True)
                gpu[i*132+130:i*132+132].copy_(gpu[e.n*132:],non_blocking=True)
            # Fixed-size slot copy includes unused tail positions. Report
            # actual D2D payload separately even when no token was emitted.
            for tensor in e.att.private:
                view=tensor.view(132,e.att.slots,55,96)
                view[:,dst:dst+e.tail].copy_(view[:,src:src+e.tail],non_blocking=True)
            for tensor in (e.embeds,e.states):
                tensor[dst:dst+e.tail].copy_(tensor[src:src+e.tail],non_blocking=True)
            end.record()
        self.handoff.append((i,j,34*self.bpb+133*e.tail*21120))
        self.log.append((i,a,j,-1,False,0,2*self.bpb,start,end))
        self.issued[i]=[(3,end)]
        for k in order:
            if k!=3:
                ev=self.move(i,a,j,k,None,None,False,False)
                self.issued[i].append((k,ev))
        self.in_buffer=None

    def finish(self):
        assert self.in_buffer is None and self.recovery is None
        super().finish()

    def extra(self):
        return dict(prefetch=[[j,n,self.start.elapsed_time(t)] for j,n,t in self.timeline],
                    d2d=self.handoff,repairs=self.repairs)
