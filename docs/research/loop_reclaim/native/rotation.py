"""A slot alternates between two distinct stateful requests. No CUDA code here."""
from collections import Counter
from copy import deepcopy
from time import perf_counter

from frontier import Node,order,step

MODES=("restart","ids","root_ids","pair_ids","chain")
POLICIES=("layer","rotate","path","turn","page","back","descending","head2")


STARTS=("eager","one","paced","wave","finish")


def due(t,q,c,start,i,k):
    """Return the cumulative quota or None if this slot should still run A."""
    if start=="finish":
        return c*q if not t else None
    if t:
        return q*((t+1)//2) if t<2*c else None
    if start=="eager":
        return 0
    # Always leave at least one token for the next A turn. An R8 step
    # can commit up to 4 positions. Never ask for a fifth live position.
    if start=="one":
        return 0 if k else None
    if start=="paced":
        return 0 if k>=1+i else q-4
    # Release each slot after one real delivery for its current owner.
    return 1


def plan(policy,depths):
    # Shape-blind comparators. "back" stripes across slots in frontier.order.
    if policy in ("descending","head2"):
        fixed=(3,2,1,0) if policy=="descending" else (3,2,0,1)
        return [(i,d) for i in range(len(depths)) for d in fixed]
    return order(policy,depths)


DONATE={"free":4,"three":3,"two":2,"root":1,"terminal":4,"mid":3}


def offer(name,transfer,current,turns,masks,counts,q,rounds,policy,tick):
    """Move disjoint immutable bands while the old owner is still computing."""
    changes=[]
    for i,r in enumerate(current[:len(masks)]):
        t=turns[i]
        if not (0<t<2*rounds and masks[i]==15 and counts[i]):
            continue
        final=t+1==2*rounds
        if (name=="terminal" and not final) or (name=="mid" and final):
            continue
        if len(r.sent)+1!=q*((t+1)//2) or r.path[0].depth!=6:
            continue
        assert counts[i]==len(r.path)
        counts[i]=min(counts[i],DONATE[name])
        live=r.depths()[:counts[i]]
        priority=[3,2,0,1] if policy=="head2" else [3,2,1,0]
        bands=[k for k in priority if k not in live]
        if bands:
            transfer.offer(i,t+1,bands)
            changes.append([tick,i,t+1,bands])
    return changes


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


def rotate(engine,transfer,rs,m,q,rounds,mode,policy,*,group=False,opening="eager",donate="",timer=perf_counter):
    """Measure the whole sequence including every handoff and CPU decision."""
    n=engine.n
    assert 0<m<n and len(rs)==n+m and q>=4 and rounds>=1
    assert mode in MODES and policy in POLICIES
    assert opening in STARTS and (not group or opening=="eager")
    assert opening in ("finish","eager") or q>=5
    if donate:
        assert donate in DONATE and not group and opening=="paced"
        assert policy in ("head2","descending") and mode=="chain"
    offers=[]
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
        quotas=[due(turns[i],q,rounds,opening,i,len(log)) for i in range(m)]
        owed=[v is not None and len(rs[index(i,turns[i],n)].sent)>=v
              for i,v in enumerate(quotas)]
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
            local=plan(policy,[r.depths() for r in incoming])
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
        if donate:
            offers.extend(offer(donate,transfer,current,turns,masks,counts,q,rounds,policy,len(log)))
        at=step(engine,current,counts,stats,ms)
        log.append([round(at,4),turns[:m],masks,paths,counts])
    assert all(t==(1 if opening=="finish" else 2*rounds) for t in turns[:m])
    transfer.finish()
    total=ms()
    return dict(donate=donate,offers=offers,opening=opening,snapshot=mode,policy=policy,barrier=group,ms=round(total,4),
                trace=log,switches=switches,transfers=transfer.results(),
                times=[[round(t,4) for t in r.sent] for r in rs],
                tokens=[r.outputs for r in rs],stats=dict(stats),
                rows=dict(engine.counts),calls=dict(engine.calls))
