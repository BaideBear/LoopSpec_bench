"""One order per short, independently admitted validation process."""
from pathlib import Path
import sys

from eot_inputs import HERE,digest
from weave_policy import cfg_for


def config(n,order):
    assert n in (98,99) and order in (0,1)
    cfg=cfg_for(n,20)
    return cfg|dict(arms=cfg["arms"][::1-2*order],repeats=1,order=order)


def execute(target,n,order):
    import torch
    import weave_bench as harness
    base=harness.sources
    harness.sources=lambda:base()|{"weave_validate.py":digest(HERE/"weave_validate.py")}
    harness.cfg_for=lambda batch,rate: config(batch,order)
    with torch.cuda.stream(torch.cuda.Stream()):
        harness.bench(target,n,20)


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
