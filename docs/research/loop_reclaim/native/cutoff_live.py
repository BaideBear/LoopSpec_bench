"""Independent online cross-user host issue order on top of the native wire harness."""
from copy import deepcopy
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
import torch

import eot_runtime
from pace_fifo import Ticket
from pool_memory import BandPool
import wire_live as original
from cutoff_feed import IssueThread,Physical


class Live(original.Live):
    def reset(self):
        BandPool.reset(self)
        self.ready_keys=set()
        self.feed=IssueThread(self.dispatch,self.rate,self.tick,self.submit)
        self.feed.epoch=perf_counter()

    def amount(self,j,b):
        if (j,b) in self.encoded:
            return len(self.encoded[j,b][1])
        return sum(x.nbytes for x in self.source[j,b])

    def enter(self,j,r):
        self.lanes[r.idx]=j
        path=r.depths()
        private=21120*(4096+sum(3+32*d for d in path if d))
        sizes={b:self.amount(j,b) for b in range(4)}
        sizes[-1]=private
        self.feed.offer(j,-1,r.idx,deepcopy(r),private,(path,self.at[j],sizes))

    def push(self,j,d,slot):
        ticket=Ticket()
        self.cache_frame[slot]=(j,d)
        self.events.append(ticket)
        self.feed.offer(j,d,slot,ticket,self.amount(j,d))

    def ready(self):
        self.feed.check()
        seq=self.feed.sent
        while self.done<len(seq) and seq[self.done][1].query():
            self.done+=1
        return self.done

    def wait(self):
        assert self.done<len(self.events)
        self.feed.ticket(self.done).synchronize()


def measure(e,tx,rs,cfg,key,timeline,act):
    mode,dispatch,rate=key.split(".")
    tx.at=timeline
    tx.tick=cfg["tick_ms"]
    tx.dispatch=dispatch
    with patch.object(eot_runtime,"Cache",partial(Physical,tx=tx)):
        r=original.measure(e,tx,rs,cfg,mode+"."+rate,timeline,act)
    f=tx.feed
    t=r["origin"]
    r.update(dispatch=dispatch,epoch=(f.epoch-t)*1000,
        offers=[[j,b,l,(s-t)*1000,amount] for j,b,l,s,amount in f.offers],
        choices=[[(d-t)*1000,n,k] for d,n,k in f.steps])
    return r


def execute(target,n,rep):
    import weave_bench as harness
    from cutoff_inputs import config,batch
    from eot_inputs import digest,HERE
    cfg=config(n,rep)
    assert not target.exists()
    extra=original.EXTRA+("cutoff_live.py","cutoff_policy.py","cutoff_inputs.py","cutoff_feed.py")
    base=harness.sources
    harness.sources=lambda:base()|{f:digest(HERE/f) for f in extra}
    harness.cfg_for=lambda i,rate:cfg
    harness.batch=lambda i:(batch(i),None)
    harness.measure=measure
    harness.Restores=Live
    with torch.cuda.stream(torch.cuda.Stream()):
        Live.codec=original.Codec()
        harness.checkpoint=Live.codec.snapshot
        harness.bench(target,n,20)


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
