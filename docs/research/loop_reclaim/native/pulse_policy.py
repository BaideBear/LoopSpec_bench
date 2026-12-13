"""Bound projection lookahead at a graph boundary. Only visible prefixes are inputs."""
from random import Random
from weave_policy import cfg_for

CHUNK=8
ARMS=("serial","open","fixed8","fixed12","due","stop","permuted","depth")


def config(n,rep):
    assert n in (97,98,99) and rep in (0,1)
    cfg=cfg_for(n,20)
    h=3*(n-97)
    order=list(ARMS[h:]+ARMS[:h])
    return cfg|dict(arms=order[::1-2*rep],repeats=1,order=rep,chunk=CHUNK)


def decision(arm,seed,tick,now,rows,marked,left,at,waiting):
    # (budget in groups, permitted exceptions). A negative budget is open.
    assert arm in ARMS
    if not any(k for j,i,p,k in rows):
        return -1,[]
    if arm.startswith("fixed"):
        return int(arm[5:]),[]
    if arm in ("serial","open") or not waiting:
        return -1,[]
    slack={j:at[j]+500+100*(32-left[j])-now for j,i,p,k in rows}
    runnable=[(j,p) for j,i,p,k in rows if k]
    if arm=="due":
        return (2 if any(0<slack[j]<=80 for j,p in runnable) else -1),[]
    near={j for j,p in runnable if j in marked or left[j]==1}
    if arm=="stop":
        return (2 if near else -1),[]
    # Shuffle the depth sequence as a unit, preserving every path on this step.
    # Stop, budget, runnable flags and deadlines stay with the true owner.
    seq=[p for j,i,p,k in rows]
    if arm=="permuted":
        Random(seed*977+tick).shuffle(seq)
    view={j:path for (j,i,p,k),path in zip(rows,seq,strict=True)}
    release=any(view[j]==[3] for j in near)
    if not release:
        return -1,[]
    # Urgent blocked roots and potential restarts after a correction
    # can still consume groups beyond the cap, without bypassing FIFO.
    rescue=[]
    for j,i,p,k in rows:
        root=view[j][0]
        if 0<slack[j]<=(5-root)*40 and not k:
            rescue.append([j,root])
        if k and root==3 and len(view[j])>1 and 0<slack[j]+100<=200:
            rescue.append([j,0])
    return 2,rescue
