"""Use the real loop depth carried by the selected subchain, even before its root."""
import torch
from traffic_memory import snapshot
from window_memory import WindowPool


class ChainPool(WindowPool):
    def upload(self,j,r,d,first):
        e=self.e
        assert r.idx==e.n and (self.in_buffer is None if first else self.in_buffer==j)
        assert d in r.depths()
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
