"""Hold transfer contents fixed or shrink them to the retained prefix on n33."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from carry_inputs import batch,config
from carry_policy import prepare,Restore,admission
from eot_inputs import HERE,digest
import eot_runtime
import weave_bench as harness
import wire_live as original


class Live(original.Live):
    def enter(self,j,r):
        # The FIFO worker receives a deep copy of exactly the snapshot
        # chosen for transfer. The engine can advance only the retained path.
        item=self.source_requests[j]
        item.idx=r.idx
        super().enter(j,item)


def measure(e,tx,rs,cfg,key,timeline,act):
    mode,state,gate,rate=key.split(".")
    tx.source_requests=prepare(rs,state)
    payload=[r.depths() for r in tx.source_requests]
    kept=[r.depths() for r in rs]
    ids=[[x.token for x in r.path] for r in rs]
    flags=[r.stop for r in rs]
    for j in range(8,24):
        tail=tx.seeds[j]
        assert tail.meta[1]==0
        # The original immutable host vectors retain their full storage.
        # Set the prefix length on every repetition, including full restore.
        tail.meta=(tail.meta[0],0,payload[j])
    with patch.object(eot_runtime,"Cache",partial(Restore,gate=gate,payload=payload)), \
            patch.object(eot_runtime,"admissions",partial(admission,payload=payload)):
        r=original.measure(e,tx,rs,cfg,mode+"."+rate,timeline,act)
    r.update(gate=gate,state=state,kept=kept,kept_ids=ids,kept_flags=flags,payload=payload)
    return r


def execute(target,n,o):
    assert not target.exists()
    cfg=config(n,o)
    extra=original.EXTRA+("gate_policy.py","carry_live.py","carry_inputs.py","carry_policy.py")
    base=harness.sources
    harness.sources=lambda:base()|{f:digest(HERE/f) for f in extra}
    harness.cfg_for=lambda i,rate:cfg
    harness.batch=lambda i:(batch(i),None)
    harness.Restores=Live
    harness.measure=measure
    with torch.cuda.stream(torch.cuda.Stream()):
        Live.codec=original.Codec()
        harness.checkpoint=Live.codec.snapshot
        harness.bench(target,n,20)


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
