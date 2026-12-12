"""One 8-loop step per runnable row. Checkpoint state is never an output."""
from dataclasses import dataclass,field
from time import perf_counter

from document_cadence import Node, advance

POLICIES=("bulk","page","layer","rotate","path","stripe","roots","turn",
          "back","pair","trio","burst2","spare","first","couple")


@dataclass
class Stream:
    idx: int
    limit: int
    path: list
    outputs: list=field(default_factory=list)
    sent: list=field(default_factory=list)
    tied: bool=False

    def depths(self):
        assert all(x.depth%2==0 for x in self.path)
        return [x.depth//2 for x in self.path]


def need(depths):
    """List each band once at the earliest candidate that can use it."""
    assert depths and depths==sorted(depths,reverse=True)
    assert 0<=depths[-1]<=depths[0]<4
    groups=[]
    top=4
    for d in depths:
        groups.append(list(range(d,top)))
        top=d
    if top:
        groups.append(list(range(top)))
    return groups


def order(policy,paths):
    assert policy in POLICIES and paths
    chunks=[need(p) for p in paths]
    n=len(chunks)
    if policy in ("turn","pair","trio","burst2","spare","first","couple"):
        # Group adjacent requests to put a limit on how long a later
        # candidate can be held behind other requests' first candidates.
        window={"pair":2,"trio":3,"first":1,"couple":2}.get(policy,n)
        ids=list(range(n))
        if policy in ("first","couple"):
            ids.sort(key=lambda i:len(chunks[i][0]))
        jobs=[]
        for pos,i in enumerate(ids):
            groups=chunks[i]
            if policy=="burst2":
                groups=[sum(groups[:2],[])]+groups[2:]
            if policy=="spare":
                groups=[sum(groups[:1],[]),sum(groups[1:],[])]
            for j,block in enumerate(groups):
                jobs.append((pos//window,j,len(block),pos,i,block))
        seq=[(i,k) for _,_,_,_,i,block in sorted(jobs) for k in block]
    else:
        rows=[]
        for p,groups in zip(paths,chunks):
            row=list(range(4))
            if policy=="back":
                row.reverse()
            if policy=="rotate":
                row=row[p[0]:]+row[:p[0]]
            if policy in ("path","roots"):
                row=[k for block in groups for k in block]
            rows.append(row)
        if policy in ("stripe","roots","back"):
            seq=[(i,row[j]) for j in range(4) for i,row in enumerate(rows)]
        else:
            seq=[(i,k) for i,row in enumerate(rows) for k in row]
    assert sorted(seq)==[(i,j) for i in range(n) for j in range(4)]
    return seq


def runnable(depths,ready,policy,done):
    if policy=="bulk" and not done:
        return 0
    if policy=="page" and len(ready)<4:
        return 0
    for j,d in enumerate(depths):
        if d not in ready:
            return j
    return len(depths)


def step(engine,requests,counts,stats,clock=perf_counter):
    pre,core,head=[],[],[]
    for r,n in zip(requests,counts,strict=True):
        assert 0<=n<=len(r.path)<=4
        for j,c in enumerate(r.path[:n]):
            desc=(r.idx,1+len(r.outputs)+j,c.token)
            if c.depth==0:
                pre.append((*desc,0))
            core.append((*desc,2+16*c.depth))
            head.append((*desc,130))
    assert 0<len(core)<=engine.width*engine.n
    if pre:
        engine.run("pre",pre)
    engine.run("core",core)
    engine.run("core",[(i,p,t,l+16) for i,p,t,l in core])
    # Restores original row order and calls tolist() on the head results.
    # Do NOT synchronize the device. The other CUDA stream may still be busy.
    preds=engine.run("head",head)
    now=clock()
    off=0
    for r,n in zip(requests,counts,strict=True):
        if n:
            # The multi-token update handles simultaneous maturity. No
            # outside lookup is run. Clip only an unstarted fifth leaf.
            advance(r,preds[off:off+n],now,2,"eight_copy" if r.tied else "eight",stats)
            if len(r.path)>4:
                assert len(r.path)==5 and r.path[-1].depth==0
                r.path.pop()
                stats["clipped"]+=1
            off+=n
    assert off==len(preds)
    return now


def resume(engine,requests,m,policy,seq,transfer,stats,clock):
    """Only read a band whose actual asynchronous copy has completed."""
    ready=[set() for _ in range(m)]
    available=0
    trace=[]
    while any(r.path for r in requests):
        seen=transfer.completed()
        while available<seen:
            i,d=seq[available]
            ready[i].add(d)
            available+=1
        paths=[r.depths() for r in requests]
        counts=[runnable(p,ready[i],policy,seen==len(seq)) if i<m else len(p)
                for i,p in enumerate(paths)]
        if not any(counts):
            assert seen<len(seq)
            transfer.wait(seen)
            continue
        t=step(engine,requests,counts,stats,clock)
        trace.append([round(t,4),seen,paths,counts,transfer.completed()])
    transfer.wait(len(seq)-1)
    return trace
