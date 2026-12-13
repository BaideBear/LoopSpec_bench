"""Native serving intervention. Only one independent process per queue and order."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from eot_inputs import digest,HERE
import eot_runtime
import weave_bench as harness
import wire_live as original
from gate_inputs import batch
from gate_policy import config,Gated,SUBSETS


class Live(original.Live):
    def bind(self,paths,mode,seed,act):
        if mode not in SUBSETS:
            return super().bind(paths,mode,seed,act)
        # Select whole bands, each decoded by the original direct KV kernel.
        assert len(paths)==24
        self.source={}
        self.encoded={}
        for j in range(8,24):
            for d,name in enumerate(SUBSETS[mode]):
                self.encoded[j,d]=(name,*self.codec.host[j,d,name])
        return [[] for _ in range(8)]+[list(SUBSETS[mode]) for _ in range(16)]


def measure(e,tx,rs,cfg,key,timeline,act):
    mode,gate,rate=key.split(".")
    with patch.object(eot_runtime,"Cache",partial(Gated,gate=gate)):
        r=original.measure(e,tx,rs,cfg,mode+"."+rate,timeline,act)
    r["gate"]=gate
    return r


def execute(target,n,rep):
    assert not target.exists()
    cfg=config(n,rep)
    extra=original.EXTRA+("gate_live.py","gate_inputs.py","gate_policy.py")
    base=harness.sources
    harness.sources=lambda:base()|{f:digest(HERE/f) for f in extra}
    harness.batch=lambda i:(batch(i),None)
    harness.cfg_for=lambda i,rate:cfg
    harness.Restores=Live
    harness.measure=measure
    with torch.cuda.stream(torch.cuda.Stream()):
        Live.codec=original.Codec()
        harness.checkpoint=Live.codec.snapshot
        harness.bench(target,n,20)


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
