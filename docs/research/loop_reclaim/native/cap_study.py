"""Matched threshold experiment. Only the donor eligibility test changes with k."""
from argparse import Namespace
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import sys

from horizon import arrivals
import spend_policy as base

from pool_policy import FRAMES,WIDTH,predict,lookahead
from lease_policy import dormant

ARMS=("phase9","cap0","cap1","cap2","cap3")
LIMIT={k:9 if k=="phase9" else 10 for k in ARMS}
HORIZONS=(3400,4000)
HERE=Path(__file__).parent


class Cache(base.Cache):
    def __init__(self,mode):
        assert mode in ARMS
        super().__init__("phase9" if mode=="phase9" else "strict")
        self.cap=0 if mode=="phase9" else int(mode[-1])

    def plan(self,active,paths,left,counts,done):
        # Specialize the strict planner. A cap never causes an
        # unnecessary upload of an already dormant, nonresident band.
        self.generation+=1
        tick=self.generation
        keep={(j,b) for j in active for b in paths[j][:counts[j]]}
        assert len(keep)<=WIDTH and all(self.loaded[key]<done for key in keep)
        for key in keep:
            self.last[key]=tick
        holes=sorted(set(range(FRAMES))-set(self.owner.values()),reverse=True)
        cold=[]
        loads=[]
        for order,j in enumerate(active):
            p=paths[j]
            k=counts[j]
            nxt=predict(p,k,left[j])
            rem=left[j]-int(k>0 and p[0]==3)
            for b in range(4):
                key=j,b
                if key in keep:
                    continue
                if dormant(p,left[j],b):
                    if left[j]<=self.cap and key in self.owner and self.loaded[key]<done:
                        cold.append((left[j],-b,order,key))
                    continue
                if key not in self.owner:
                    eta,idx=lookahead(nxt,rem,b)
                    blocked=k==0 and b==p[0]
                    loads.append(((not blocked,idx,eta,order,b),key))
        cold.sort(reverse=True)
        moves=[]
        for _,key in sorted(loads):
            j,b=key
            if holes:
                slot=holes.pop()
            elif cold and self.serial-done<2:
                victim=cold.pop()[-1]
                slot=self.owner.pop(victim)
                self.drops.append([tick,*victim,slot,j,b])
                del self.last[victim],self.loaded[victim]
            else:
                break
            self.repeats+=int(key in self.used)
            self.used.add(key)
            self.owner[key]=slot
            self.loaded[key]=self.serial
            self.last[key]=tick
            self.serial+=1
            moves.append([j,b,slot])
        assert len(set(self.owner.values()))==len(self.owner)<=FRAMES
        assert all(self.loaded[key]<done for key in keep)
        assert keep or self.serial>done
        return moves


def admissions(mode,*args):
    assert mode in ARMS
    return base.admissions("phase9" if mode=="phase9" else "strict",*args)


def order(batch):
    assert batch in (92,93)
    shift=0 if batch==92 else 2
    names=ARMS[shift:]+ARMS[:shift]
    # Alternate which load runs first. Reverse the entire list on pass 2.
    return [f"{ms}/{name}" for i,name in enumerate(names)
            for ms in HORIZONS[::1-2*((i+batch)%2)]]


def sources():
    return {s:sha256((HERE/s).read_bytes()).hexdigest() for s in
            ("cap_study.py","spend_policy.py","spend_admit.py")}


@contextmanager
def bind():
    import lease_runtime
    old=lease_runtime.Cache,lease_runtime.admissions
    lease_runtime.Cache,lease_runtime.admissions=Cache,admissions
    try:
        yield
    finally:
        lease_runtime.Cache,lease_runtime.admissions=old


def execute(target,batch):
    import torch
    import lease_bench
    assert not target.exists()
    seed=base.BATCH[batch][0]
    names=order(batch)
    args=Namespace(output=target,seed=seed,arms=names,repeats=2,
                   population=48,horizon_ms=4000,length=1024,initial=8,hot=2,cap=8,
                   pattern="fast",warm=12,tick_ms=40.,copy_ms=200/3,backed=True,stagger=True,committed=10)
    clocks={ms:arrivals(seed,48,8,ms) for ms in HORIZONS}
    original,old=lease_bench.serve,lease_bench.ARMS

    def serve(engine,tx,rs,cfg,key,unused_clock):
        ms,name=key.split("/")
        ms=int(ms)
        timeline=clocks[ms]
        x=original(engine,tx,rs,{**cfg,"horizon_ms":ms},name,timeline)
        x.update(horizon_ms=ms,arrivals=timeline)
        return x

    try:
        lease_bench.ARMS=tuple(names)
        lease_bench.serve=serve
        with bind(),torch.cuda.stream(torch.cuda.Stream()):
            lease_bench.bench(args)
    finally:
        lease_bench.serve,lease_bench.ARMS=original,old
    data=json.loads(target.read_text())
    del data["arrivals"],data["cfg"]["horizon_ms"]
    data["clocks"]=list(HORIZONS)
    data["sources"].update(sources())
    target.write_text(json.dumps(data,separators=(",",":"))+"\n")


if __name__=="__main__":
    execute(Path(sys.argv[1]),int(sys.argv[2]))
