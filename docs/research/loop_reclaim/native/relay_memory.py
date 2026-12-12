"""Evict a temporary visitor only when another can use its final band."""
import torch

from band_memory import BandPool
from traffic_memory import snapshot


class RelayPool(BandPool):
    def reset(self):
        super().reset()
        self.evictions=[]

    def displace(self,j,r):
        assert self.in_buffer==j and self.available() and r.idx==self.e.n
        assert len(r.sent)==1 and j not in self.dirty and r.path
        # The CPU observes an early output only after the head event.
        # Save the reachable state on the copy stream before overwriting
        # the temporary slot. A subsequent switch on load is ordered too.
        begin=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.load):
            begin.record()
            n=snapshot(self.dynamic[j],self.e,r,self.tx,True)
            end.record()
        self.dirty.add(j)
        self.evictions.append((j,n,begin,end))
        self.in_buffer=None

    def extra(self):
        return dict(**super().extra(),displaced=[
            [j,n,self.start.elapsed_time(a),self.start.elapsed_time(b)] for j,n,a,b in self.evictions])
