"""One GPU trial, using the primary Huginn driver and the bounded-exception policies."""
from argparse import Namespace
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import sys

import spend_policy as policy

BATCH=policy.BATCH
HERE=Path(__file__).parent


@contextmanager
def bind():
    # One foreground process per experiment. Route only the scheduling
    # calls of the archived driver and restore them even after a failure.
    import lease_runtime
    old=(lease_runtime.Cache,lease_runtime.admissions)
    lease_runtime.Cache,lease_runtime.admissions=policy.Cache,policy.admissions
    try:
        yield
    finally:
        lease_runtime.Cache,lease_runtime.admissions=old


def order(n):
    _,shift=BATCH[n]
    a=policy.ARMS
    return list(a[shift:]+a[:shift])


def sources():
    return {name:sha256((HERE/name).read_bytes()).hexdigest() for name in
            ("spend_study.py","spend_policy.py","spend_admit.py")}


def execute(target,n):
    import torch
    import lease_bench
    assert not target.exists()
    seed,_=BATCH[n]
    args=Namespace(output=target,seed=seed,arms=order(n),repeats=2,
                   population=48,horizon_ms=4000,length=1024,initial=8,hot=2,cap=8,
                   pattern="fast",warm=12,tick_ms=40.,copy_ms=200/3,backed=True,stagger=True,committed=10)
    old=lease_bench.ARMS
    try:
        lease_bench.ARMS=policy.ARMS
        with bind(),torch.cuda.stream(torch.cuda.Stream()):
            lease_bench.bench(args)
    finally:
        lease_bench.ARMS=old
    d=json.loads(target.read_text())
    d["sources"].update(sources())
    target.write_text(json.dumps(d,separators=(",",":"))+"\n")


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]))
