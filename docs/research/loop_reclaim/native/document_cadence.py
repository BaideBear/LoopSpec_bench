"""Elastic readout boundaries in one fixed-capacity Huginn batch.

Here Node.depth and Request.ages count *four* loops, not eight.
Every core graph advances one unit. All real reads use the original
physical layer, even if a previous epoch ended at another depth.
"""
from collections import Counter
from time import perf_counter, sleep

import document_recycle as recycle
from document_stream import Request, Node, invalidate, positions, submit


POLICIES=("eight","four","four8","four_limited","switch","slack")+recycle.POLICIES


def select(live, cap, policy):
    streams=[r for r in live if not r.pending]
    inputs=sorted((r for r in live if r.pending),
                  key=lambda r:(8*len(r.ages)-sum(r.ages),r.idx))
    fast=policy.startswith("four")
    if policy.split("_",1)[0]=="switch":
        fast=8*len(live)<=cap
    if policy=="slack":
        fast=(sum(min(8,r.limit-len(r.outputs)) for r in streams)
              +sum(r.pending for r in inputs)<=cap)
    q=1 if fast and streams else 2
    counts={r.idx:min(4,len(r.path)) for r in streams}
    free=cap-sum(counts.values())
    assert free>=0
    for r in inputs:
        counts[r.idx]=min(free,r.pending)
        free-=counts[r.idx]
    extras=sorted((i,r.sent[-1],r.idx) for r in streams for i in range(4,len(r.path)))
    for i,_,idx in extras[:free]:
        assert counts[idx]==i
        counts[idx]+=1
    return q,counts


def prompt_steps(r, n, q):
    """A paused left neighbor can be just four loops ahead after a switch.

    The least-advanced-first selection guarantees all first steps. Enforce
    the remaining causal bound individually for the second graph.
    """
    prev=-2
    stop=8
    for j in positions(r.ages,r.done,n,True):
        if j!=prev+1:
            stop=r.ages[j-1] if j else 8
        stop=min(stop,r.ages[j]+q)
        assert r.ages[j]<stop<=8
        yield j,stop
        prev=j


def advance(r, preds, now, q, policy, stats):
    """Commit the longest verified prefix, including simultaneous R32s."""
    path=r.path
    assert 0<len(preds)<=len(path)
    for c in path[:len(preds)]:
        c.depth=min(8,c.depth+q)
    more=policy in recycle.POLICIES
    if more:
        r.discarded=[]
    shift=0
    for i,pred in enumerate(preds):
        c=path[i]
        if c.depth==8:
            assert i==shift
            r.outputs.append(pred)
            r.sent.append(now)
            shift+=1
            stats["simultaneous"]+=int(shift>1)
            if len(r.outputs)==r.limit:
                assert len(path)==shift
                break
        if i+1<len(path):
            if policy=="four8" and c.depth%2:
                continue
            if path[i+1].token==pred:
                if c.depth==8:
                    if more:
                        recycle.charge([path[i+1]],True,stats)
                    stats["accepted"]+=1
                    stats["accepted_held"]+=int(path[i+1].held)
                continue
            stats["miss" if c.depth==8 else "corrected"]+=1
            stats["discarded_mature"]+=sum(x.depth==8 for x in path[i+1:])
            if more:
                # preds[i] replaces input i+1. The next predictions
                # guess inputs i+2 onward under the now-invalid prefix.
                r.discarded=preds[i+1:]
                recycle.charge(path[i+1:],False,stats)
            invalidate(path[i+1:],stats)
            del path[i+1:]
        outstanding=len(path)-shift
        width=16 if more else (4 if policy=="four_limited" else 8)
        if outstanding<width and len(r.outputs)+outstanding<r.limit:
            path.append(Node(pred))
            stats["proposed"]+=int(c.depth!=8)
        break
    del path[:shift]
    assert len(r.outputs)+len(path)<=r.limit
    assert bool(path)==(len(r.outputs)<r.limit)
    assert len(path)<=(16 if more else 8) and all(0<=c.depth<8 for c in path)
    assert all(a.depth>=b.depth if more else a.depth>b.depth for a,b in zip(path,path[1:]))


def serve(engine, arrivals, limits, policy, *, slots=None, sync=lambda:None,
          clock=perf_counter, wait=sleep):
    prompts=engine.batch.suffixes
    slots=slots or engine.n
    assert 1<=slots<=engine.n and engine.width==4 and engine.streaming
    assert len(arrivals)==len(limits)==len(prompts) and arrivals[0]==0
    assert sorted(arrivals)==arrivals
    assert all(len(p)+k-1<=engine.tail for p,k in zip(prompts,limits))
    assert policy in POLICIES
    queue=[Request(i,s,limits[i],arrivals[i]) for i,s in enumerate(prompts)]
    free=list(reversed(range(slots)))
    cap=engine.n*engine.width
    live=[]
    next_id=0
    stats=Counter()
    log=[]
    last_q=0
    engine.head_skip={}
    engine.reset_stats()
    engine.split=False
    sync()
    start=clock()
    if policy in recycle.POLICIES:
        docs=[engine.batch.docs[j] for j in engine.batch.owners]
    while live or next_id<len(queue):
        elapsed=1000*(clock()-start)
        if not live and queue[next_id].arrival>elapsed:
            wait((queue[next_id].arrival-elapsed)/1000)
            continue
        binding={}
        while next_id<len(queue) and queue[next_id].arrival<=elapsed and free:
            r=queue[next_id]
            r.slot=free.pop()
            r.admit=elapsed
            binding[r.slot]=r.idx
            live.append(r)
            next_id+=1
        if binding:
            engine.bind(binding)
        assert live and len(live)+len(free)==slots
        q,counts=select(live,cap,policy)
        if policy in recycle.POLICIES:
            recycle.fill(live,docs,counts,cap,policy,stats)
        stats["changes"]+=int(last_q!=0 and q!=last_q)
        stats["fast"]+=int(q==1)
        last_q=q
        pre,core,second,head=[],[],[],[]
        chosen={}
        pref=dec=paused=p2=d2=0
        for r in live:
            n=counts[r.idx]
            if r.pending:
                pref+=n
                chosen[r.idx]=list(prompt_steps(r,n,q))
                for j,stop in chosen[r.idx]:
                    age=r.ages[j]
                    row=(r.slot,j+1,r.prompt[j])
                    if not age:
                        assert j==r.frontier
                        r.frontier+=1
                        pre.append((*row,0))
                    core.append((*row,2+age*16))
                    if stop==age+2:
                        second.append((*row,2+(age+1)*16))
                        p2+=1
                    elif q==2 and age<7:
                        stats["causal_stops"]+=1
                    if stop==8:
                        head.append((*row,130))
                continue
            dec+=n
            for i,c in enumerate(r.path):
                if i>=n:
                    paused+=1
                    if c.depth:
                        c.held=True
                        stats["held"]+=1
                    continue
                row=(r.slot,len(r.prompt)+len(r.outputs)+i,c.token)
                if not c.depth:
                    pre.append((*row,0))
                core.append((*row,2+c.depth*16))
                if q==2:
                    if c.depth<7:
                        second.append((*row,2+(c.depth+1)*16))
                        d2+=1
                    else:
                        stats["parked"]+=1
                head.append((*row,130))
        assert 0<pref+dec==len(core)<=cap and p2+d2==len(second)
        submit(engine,"pre",pre)
        submit(engine,"core",core)
        submit(engine,"core",second)
        preds=submit(engine,"head",head)
        sync()
        now=1000*(clock()-start)
        cursor=sent=0
        continuing=[]
        for r in live:
            before=len(r.outputs)
            if r.pending:
                for j,stop in chosen[r.idx]:
                    r.ages[j]=stop
                    if stop==8:
                        assert r.done==j
                        r.done+=1
                        cursor+=1
                if not r.pending:
                    token=preds[cursor-1]
                    r.outputs.append(token)
                    r.sent.append(now)
                    r.path=[Node(token)]
            else:
                n=counts[r.idx]
                advance(r,preds[cursor:cursor+n],now,q,policy,stats)
                cursor+=n
            sent+=len(r.outputs)-before
            if len(r.outputs)==r.limit:
                free.append(r.slot)
            else:
                continuing.append(r)
        assert cursor==len(preds)
        log.append([round(now,4),len(live),len(binding),pref,dec,
                    len(pre),len(head),paused,sent,q,p2,d2])
        live=continuing
    sync()
    total=1000*(clock()-start)
    essential=sum(len(r.prompt)+r.limit-1 for r in queue)
    assert engine.counts["core"]==8*essential+stats["waste"]
    assert engine.counts["pre"]==essential+stats["rejected"]-stats["unstarted"]
    assert stats["accepted"]+stats["rejected"]==stats["proposed"]
    for origin in ("copy","recycle"):
        assert stats[origin+"_tries"]==stats[origin+"_kept"]+stats[origin+"_lost"]
    return dict(policy=policy,ms=round(total,4),stats=dict(stats),ticks=log,
                calls=dict(engine.calls),rows=dict(engine.counts),slots=slots,
                admitted=[round(r.admit,4) for r in queue],used=[r.slot for r in queue],
                tokens=[r.outputs for r in queue],
                times=[[round(v,4) for v in r.sent] for r in queue])
