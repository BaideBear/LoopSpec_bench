"""A slot alternates between two distinct stateful requests. No CUDA code here."""
from collections import Counter
from copy import deepcopy
from time import perf_counter

from frontier import Node,order,step

MODES=("restart","ids","root_ids","pair_ids","chain")
POLICIES=("layer","rotate","path","turn","page","back")


def truncate(r,mode):
    """Keep all token IDs where allowed, but retain only a left prefix of states."""
    if not r.path:
        return
    assert r.path[0].token==r.outputs[-1]
    r.tied=True
    if mode=="restart":
        r.path=[Node(r.outputs[-1])]
        return
    k={"ids":0,"root_ids":1,"pair_ids":2,"chain":4}[mode]
    r.path=r.path[:k]+[Node(x.token) for x in r.path[k:]]


def index(slot,turn,n):
    return slot+(turn%2)*n


def eligible(path,mask,policy):
    if policy=="page" and mask!=15:
        return 0
    for i,d in enumerate(path):
        if not (mask>>d)&1:
            return i
    return len(path)


def setup(original,n,m,q,rounds,mode):
    allreq=deepcopy(original)
    for i,r in enumerate(allreq):
        assert r.idx==i%n and r.path and r.outputs
        r.limit=len(r.outputs)+rounds*q*(2 if m<=i<n else 1)
        r.sent=[]
        if i>=n:
            truncate(r,mode)
        assert len(r.path)<=r.limit-len(r.outputs)
    return allreq


def rotate(engine,transfer,rs,m,q,rounds,mode,policy,*,group=False,timer=perf_counter):
    """Measure the whole sequence including every handoff and CPU decision."""
    n=engine.n
    assert 0<m<n and len(rs)==n+m and q>=4 and rounds>=1
    assert mode in MODES and policy in POLICIES
    turns=[0]*n
    engine.reset_stats()
    stats=Counter()
    log=[]
    switches=[]
    transfer.reset()
    start=timer()
    def ms():
        return 1000*(timer()-start)
    while any(r.path for r in rs):
        masks=transfer.masks()
        owed=[turns[i]<2*rounds and len(rs[index(i,turns[i],n)].sent)>=q*((turns[i]+1)//2)
              for i in range(m)]
        work=[i for i in range(m) if owed[i] and masks[i]==15]
        if group and len(work)<m:
            work=[]
        if work:
            started=ms()
            outgoing=[]
            incoming=[]
            changes=[]
            for i in work:
                prev=rs[index(i,turns[i],n)]
                old=prev.depths()
                truncate(prev,mode)
                turns[i]+=1
                cur=rs[index(i,turns[i],n)]
                assert cur.path and prev.idx==cur.idx==i
                outgoing.append(prev)
                incoming.append(cur)
                changes.append([i,turns[i],len(prev.outputs),old,prev.depths(),
                                len(cur.outputs),cur.depths()])
                masks[i]=0
                owed[i]=False
            local=order(policy,[r.depths() for r in incoming])
            seq=[(work[i],band) for i,band in local]
            transfer.exchange(changes,outgoing,incoming,seq)
            switches.append([round(started,4),changes,seq])
            masks=transfer.masks()
        current=[rs[index(i,t,n)] for i,t in enumerate(turns)]
        paths=[r.depths() for r in current]
        counts=[(0 if owed[i] else eligible(p,masks[i],policy)) if i<m else len(p)
                for i,p in enumerate(paths)]
        if not sum(counts):
            transfer.wait()
            continue
        at=step(engine,current,counts,stats,ms)
        log.append([round(at,4),turns[:m],masks,paths,counts])
    assert all(t==2*rounds for t in turns[:m])
    transfer.finish()
    total=ms()
    return dict(snapshot=mode,policy=policy,barrier=group,ms=round(total,4),
                trace=log,switches=switches,transfers=transfer.results(),
                times=[[round(t,4) for t in r.sent] for r in rs],
                tokens=[r.outputs for r in rs],stats=dict(stats),
                rows=dict(engine.counts),calls=dict(engine.calls))
