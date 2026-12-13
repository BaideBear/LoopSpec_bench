"""Reuse the frozen EOS harness with an independent FIFO upload thread in every arm."""
import sys
from pathlib import Path
from copy import deepcopy

import torch
import eot_bench as base
from eot_inputs import HERE,digest
from eot_policy import settings
from eot_runtime import serve
from pool_memory import BandPool
from pool_policy import frame
from pace_fifo import Feeder,Ticket,plan


class PacedPool(BandPool):
    def reset(self):
        super().reset()
        self.feed=Feeder(self.rate,self.submit)

    def enter(self,j,r):
        # Freeze the destination before passing work to the upload thread.
        self.lanes[r.idx]=j
        self.feed.put(j,-1,r.idx,deepcopy(r))

    def push(self,j,d,slot):
        ticket=Ticket()
        self.cache_frame[slot]=(j,d)
        self.events.append(ticket)
        self.feed.put(j,d,slot,ticket)

    @torch.inference_mode()
    def submit(self,j,d,slot,arg):
        if d==-1:
            # BandPool.enter also publishes lanes. Use its copy logic
            # without overwriting the main thread's newer ownership.
            from pool_policy import ends
            from traffic_memory import snapshot
            a,b=ends(slot)
        start,end=self.pairs[len(self.log)]
        with torch.cuda.stream(self.load):
            start.record()
            if d==-1:
                assert slot==arg.idx
                size=snapshot(self.seeds[j],self.e,arg,self.rx,False)
                size+=self._copy(j,0,a,2)+self._copy(j,130,b,2)
            else:
                size=self._copy(j,2+32*d,frame(slot),32)
            end.record()
        self.log.append((j,d,slot,size,start,end))
        if d>=0:
            arg.publish(end)
        return size

    def ready(self):
        self.feed.check()
        return super().ready()

    def wait(self):
        self.feed.check()
        super().wait()

    def finish(self):
        self.feed.finish()
        super().finish()


def measure(e,tx,streams,cfg,key,at):
    mode,rate=key.split(".")
    tx.rate=int(rate)
    row=serve(e,tx,streams,cfg,mode,at)
    row.update(rate=tx.rate,issues=[
        [(t-row["origin"])*1000 for t in entry[:3]]+[entry[3]] for entry in tx.feed.log])
    assert len(row["issues"])==len(row["transfers"])
    return row


def main():
    # Inject only the four experiment hooks into this process. Old
    # programs and their recorded source manifests remain untouched.
    old=base.sources
    files=["pace_fifo.py","pace_bench.py"]
    base.sources=lambda:old()|{f:digest(HERE/f) for f in files}
    base.settings=lambda n:settings(n)|dict(arms=plan(n))
    base.BandPool=PacedPool
    base.serve=measure
    with torch.cuda.stream(torch.cuda.Stream()):
        base.bench(Path(sys.argv[1]),int(sys.argv[2]),2500)


if __name__=="__main__":
    main()
