"""Preselect host encodings using only paused paths, never reference answers."""
from random import Random

UNIFORM=("kv","x","exp","xe","delta","xd")
MIXED=("one","half","three","path","permuted","back")
ARMS=UNIFORM+MIXED


def config(n,rep):
    assert n in (101,102) and rep in (0,1)
    seed=158+n-101
    steps=[0,1,2,3]*6
    Random(seed*113+989).shuffle(steps)
    shift=5*(n-101)
    # Each policy is measured at both rates in opposite halves.
    keys=ARMS[shift:]+ARMS[:shift]
    arms=[f"{k}.{(0,20)[(i+r)%2]}" for r in (0,1) for i,k in enumerate(keys)]
    return dict(n=24,initial=8,seed=seed,max_tokens=32,length=1024,warm=steps,
                tick_ms=40.,guard_ms=1250,arms=arms[::1-2*rep],repeats=1,horizon_ms=1050,
                cap=8,backed=True,order=rep)


def layout(mode,paths,seed):
    assert len(paths)==24 and mode in ARMS
    if mode in UNIFORM:
        return [[] for _ in range(8)]+[[mode]*4 for _ in paths[8:]]
    choices=[[] for _ in range(8)]
    for j in range(8,len(paths),8):
        group=[]
        for p in paths[j:j+8]:
            assert p==sorted(set(p),reverse=True) and 0<=min(p)<=max(p)<=3
            keep={"one":1,"half":2,"three":3}.get(mode)
            if keep is not None:
                hidden=set(range(keep))
            else:
                root=p[0]
                second=p[1] if len(p)>1 else (root+1)%4
                active={root,second}
                hidden=active if mode=="back" else set(range(4))-active
            group.append(["xd" if b in hidden else "delta" for b in range(4)])
        if mode=="permuted":
            Random(seed*971+j).shuffle(group)
        choices.extend(group)
    return choices
