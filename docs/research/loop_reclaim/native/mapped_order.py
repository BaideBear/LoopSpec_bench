"""One order diagnostic. Keep all runtime algorithms and GC settings unchanged."""
from argparse import Namespace
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import mapped_bench
from mapped_runtime import serve

ORDER=("slots","reserve","relay","copy","rename","preload","flat","late")


def repeat(root,output):
    # Reuse seed 143 without loading old results into the benchmark process.
    assert (root/"traffic83.json").exists()
    c=dict(seed=143,cap=8,initial=8,hot=2,pattern="fast",length=1024,
           backed=True,tick_ms=40.,copy_ms=200/3,warm=12,
           horizon_ms=4000,stagger=True,committed=10)
    assert ORDER[2]==mapped_bench.ARMS[6] and ORDER[6]==mapped_bench.ARMS[2]
    assert not output.exists() and gc.isenabled()
    marks=[]
    runs=[]
    start=perf_counter()
    threshold=list(gc.get_threshold())

    def stamp(phase,info):
        marks.append((perf_counter(),phase,info["generation"]))

    def observe(e,tx,rs,cfg,mode,arrivals):
        origin=None
        def clock():
            nonlocal origin
            t=perf_counter()
            if origin is None:
                origin=t
            return t
        row=serve(e,tx,rs,cfg,mode,arrivals,clock=clock)
        runs.append((origin,mode))
        return row

    args=Namespace(output=output,population=48,repeats=2,arms=list(ORDER),
                   **c)
    mapped_bench.serve=observe
    gc.callbacks.append(stamp)
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            mapped_bench.bench(args)
    finally:
        gc.callbacks.remove(stamp)
        mapped_bench.serve=serve
    assert threshold==list(gc.get_threshold()) and gc.isenabled()
    d=json.loads(output.read_text())
    assert len(runs)==len(d["runs"])==16
    assert len(marks)%2==0
    events=[]
    for a,b in zip(marks[::2],marks[1::2],strict=True):
        assert a[1]=="start" and b[1]=="stop" and a[2]==b[2] and b[0]>=a[0]
        events.append([a[2],1000*(a[0]-start),1000*(b[0]-start)])
    for row,(origin,mode) in zip(d["runs"],runs,strict=True):
        assert mode==row["arm"]
        row["start"]=1000*(origin-start)
    d["gc"]=dict(enabled=True,threshold=threshold,events=events)
    d["sources"]["mapped_order.py"]=sha256(Path(__file__).read_bytes()).hexdigest()
    output.write_text(json.dumps(d,separators=(",",":"))+"\n")


if __name__=="__main__":
    repeat(Path(sys.argv[1]),Path(sys.argv[2]))
