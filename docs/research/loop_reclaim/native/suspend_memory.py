"""Eviction-side retention of the original last recurrent band on the GPU."""
import torch
from band_memory import BandPool


class SuspendPool(BandPool):
    def reset(self):
        super().reset()
        self.parked=[]

    def park(self,i,j,r):
        e=self.e
        assert self.in_buffer is None and r.idx==i and r.depths()[0]==3
        assert self.masks()[i]==15 and len(e.att.prefix[0])==e.n*132+34
        # Previous admission must have finished before this storage is reused.
        assert self.masks().count(15)==e.n
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        src=i*e.tail
        dst=e.n*e.tail
        for gpu in e.att.prefix:
            gpu[e.n*132:].copy_(gpu[i*132+98:(i+1)*132],non_blocking=True)
        for tensor in e.att.private:
            view=tensor.view(132,e.att.slots,55,96)
            view[:,dst:dst+e.tail].copy_(view[:,src:src+e.tail],non_blocking=True)
        for tensor in (e.embeds,e.states):
            tensor[dst:dst+e.tail].copy_(tensor[src:src+e.tail],non_blocking=True)
        end.record()
        # The compute stream sees its own copies. The save and load chain
        # cannot overwrite the old slot before its last read here.
        self.save.wait_event(end)
        self.parked.append((i,j,34*self.bpb+133*e.tail*21120,start,end))
        self.in_buffer=j

    def move(self,i,a,b,k,old,new,spill,early):
        # Keep a full host backup of an initially unbacked long prefix,
        # even its retained band. The tail remains authoritative on device.
        if self.in_buffer==a:
            assert not early
            old=None
        return super().move(i,a,b,k,old,new,spill,early)

    def extra(self):
        assert not self.timeline
        return dict(parked=[[i,j,n,self.start.elapsed_time(x),self.start.elapsed_time(y)]
                           for i,j,n,x,y in self.parked],d2d=self.handoff)
