"""Recycle each 4-loop half of the long KV window after its final GPU read."""
import torch

from window_engine import WindowEngine
from window_memory import WindowPool

POLICY={"lead24":"walk24","lead_guarded":"guarded","predict24":"walk24","predict_guarded":"guarded"}
ARMS=("joint_fifo","walk24","lead24","predict24","guarded_first","guarded","lead_guarded","predict_guarded")


def target(mode,current,path,sent):
    assert path[0]==current
    if current!=3:
        # A root at R0/R8/R16 always survives this step. Only its
        # descendants can be invalidated by the intermediate read.
        return current+1
    if mode.startswith("predict") and sent+1<3 and len(path)>1:
        return path[1]
    return None


class SplitEngine(WindowEngine):
    listener=None

    def run(self,name,rows):
        hook=self.listener
        if hook is None or name!="core":
            return super().run(name,rows)
        guest=[layer for slot,_,_,layer in rows if slot==self.n]
        if not guest:
            return super().run(name,rows)
        assert len(guest)==1
        h=(guest[0]-2-32*self.window)//16
        assert h in (0,1)
        hook.before(h)
        result=super().run(name,rows)
        hook.after(h)
        return result


class SplitPool(WindowPool):
    def reset(self):
        super().reset()
        self.partial_copy=None
        self.active_ref=None
        self.waves=[]
        self.consumed=[]
        self.e.listener=self if self.mode in POLICY else None

    def load_band(self,j,r,first):
        self.partial_copy=None
        self.active_ref=r
        super().load_band(j,r,first)

    def available(self):
        # A still-copying successor is issued with two explicit device
        # dependencies below. The CPU never pretends the DMA has finished.
        if self.partial_copy is not None:
            return self.in_buffer is not None
        return super().available()

    def before(self,h):
        if self.partial_copy is not None:
            index=self.partial_copy
            ready=self.waves[index][4][h][-1]
            start=torch.cuda.Event(enable_timing=True)
            entered=torch.cuda.Event(enable_timing=True)
            start.record()
            torch.cuda.current_stream().wait_event(ready)
            entered.record()
            self.consumed.append((index,self.e.calls["head"],h,start,entered))

    def after(self,h):
        e=self.e
        r=self.active_ref
        assert self.active and self.in_buffer is not None and r.idx==e.n
        if not h:
            self.future=target(self.mode,e.window,r.depths(),len(r.sent))
            self.parts=[]
        if self.future is not None:
            j=self.in_buffer
            d=self.future
            # One event after the last use of these exact 16 planes,
            # one after their overwrite on the upload stream. This stream
            # also serializes admission, displacement and recovery.
            read,begin,ready=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            read.record()
            bank,doc=self.history(j)
            with torch.cuda.stream(self.load):
                self.load.wait_event(read)
                begin.record()
                for gpu,host in zip(e.att.storage,bank,strict=True):
                    start=doc*132+2+d*32+h*16
                    dst=132*e.n+h*16
                    gpu[dst:dst+16].copy_(host[start:start+16],non_blocking=True)
                ready.record()
            self.parts.append((read,begin,ready))
        if h:
            self.partial_copy=None
            if self.future is not None:
                self.partial_copy=len(self.waves)
                self.waves.append((self.in_buffer,e.window,self.future,e.calls["head"],self.parts))
                e.window=self.future

    def extra(self):
        def ms(event):
            return self.start.elapsed_time(event)
        return dict(**super().extra(),
                    waves=[[j,d,k,step,[[ms(x) for x in part] for part in pieces],32*self.bpb]
                           for j,d,k,step,pieces in self.waves],
                    consumed=[[index,step,h,ms(start),ms(end)]
                              for index,step,h,start,end in self.consumed])
