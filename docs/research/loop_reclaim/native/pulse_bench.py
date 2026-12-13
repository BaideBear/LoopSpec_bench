"""One order per n33 process. Preserve all sources used in the original measurements."""
from pathlib import Path
import sys
import torch

import weave_bench as runner
from eot_inputs import HERE,digest
from pulse_device import Split,measure
from pulse_policy import config

EXTRA=("pulse_bench.py","pulse_runtime.py","pulse_device.py","pulse_gate.py","pulse_policy.py")


def execute(target,n,rep):
    base=runner.sources
    runner.sources=lambda:base()|{k:digest(HERE/k) for k in EXTRA}
    runner.cfg_for=lambda batch,rate:config(batch,rep)
    runner.Restores=Split
    runner.measure=measure
    with torch.cuda.stream(torch.cuda.Stream()):
        runner.bench(target,n,20)


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
