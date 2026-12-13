"""Serve fixed proposal groups while competing live requests share the same CUDA graph."""
from collections import Counter
import time

from document_cadence import advance
from rotation import eligible,plan
from traffic_reserve import priority
from window import choose


ARMS=("fifo_full","fifo_one","fifo_serial","fifo_first","fifo_sweep",
      "one","serial","first","sweep")


def select_rows(path,method,count,maximum):
    # Each group finishes before starting a new group. Until the last
    # band, the left prefix remains parked at greater depth.
    assert 0<=count<maximum<=3 and path==sorted(path,reverse=True)
    size=maximum-count
    if method in ("one","serial") or (method=="first" and not count):
        size=1
    assert size<=len(path)
    depth=path[size-1]
    ids=[i for i in range(size) if path[i]==depth]
    assert ids and all(x>depth for x in path[:ids[0]])
    return depth,ids


def fused_step(e,current,rows,ids,stats,clock):
    pre,core,head=[],[],[]
    final=False
    for (i,r),(slot,p,n) in zip(current,rows,strict=True):
        assert i==slot and r.idx==slot
        group=i==e.n
        which=ids if group else range(n)
        assert len(which)==n
        if group:
            assert all(p[j]==e.window for j in which)
            final=e.window==3
            if final:
                assert ids==list(range(n))
        for j in which:
            desc=(i,1+len(r.outputs)+j,r.path[j].token)
            if not p[j]:
                pre.append((*desc,0))
            core.append((*desc,2+32*p[j]))
            if not group or final:
                head.append((*desc,130))
    assert head and 0<len(core)<=4*e.n
    if pre:
        e.run("pre",pre)
    e.run("core",core)
    e.run("core",[(i,p,t,d+16) for i,p,t,d in core])
    preds=e.run("head",head)
    stamp=clock()
    stopped=False
    offset=0
    for (i,r),(_,p,n) in zip(current,rows,strict=True):
        if not n:
            continue
        if i==e.n and not final:
            # No provisional coda is needed for an aligned guest. There
            # may be a hole to its left in the provisional coda history.
            for j in ids:
                r.path[j].depth+=2
            continue
        values=preds[offset:offset+n]
        if i==e.n:
            stopped=any(j+1<len(r.path) and r.path[j+1].token!=y for j,y in enumerate(values))
        advance(r,values,stamp,2,"eight_copy",stats)
        if len(r.path)>4:
            assert len(r.path)==5 and r.path[-1].depth==0
            r.path.pop()
            stats["clipped"]+=1
        offset+=n
    assert offset==len(preds)
    return stamp,preds,stopped


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep):
    assert mode in ARMS and cfg["backed"]
    cap=cfg["cap"]
    assert e.n==cap==cfg["initial"]==8 and e.width==4
    owners=list(range(cap))
    for j,r in enumerate(rs):
        r.idx=j if j<cap else -1
    waiting=None
    fifo=mode.startswith("fifo_")
    method=mode.removeprefix("fifo_")
    limit=0
    observations=[]
    stats=Counter()
    events=[]
    ticks=[]
    e.reset_stats()
    tx.reset()
    started=clock()

    def elapsed():
        return (clock()-started)*1000

    while any(r.path for r in rs):
        masks=tx.masks()
        now=elapsed()
        changes=[]
        free=[i for i,j in enumerate(owners) if not rs[j].path and masks[i]==15]
        queued=[j for j,a in enumerate(arrivals) if a<=now and rs[j].path and j not in owners]
        if free:
            def rank(j):
                if fifo:
                    return arrivals[j],j
                if rs[j].sent:
                    return -2,rs[j].sent[0]+750,j
                if j==waiting:
                    return -1.5,0,j
                return priority(j,rs,arrivals,now,cfg["tick_ms"],cfg["copy_ms"],"order")
            queued.sort(key=rank)
            for i,j in zip(free,queued):
                a=owners[i]
                r=rs[j]
                assert not rs[a].path
                r.idx=i
                order=[d for _,d in plan("path",[list(dict.fromkeys(r.depths()))])]
                if j==waiting:
                    tx.admit(i,a,j,r,order)
                    changes.append([i,j,"promote"])
                    waiting=None
                else:
                    tx.switch(i,a,j,rs[a],r,order)
                    changes.append([i,j,"resume" if r.sent else "enter"])
                rs[a].idx=-1
                owners[i]=j
            masks=tx.masks()
        elif (queued and method!="full" and masks.count(15)==cap
              and (waiting is None or (not fifo and rs[waiting].sent))):
            j=(min(queued,key=lambda b:(arrivals[b],b)) if fifo else
               choose(cfg,rs,arrivals,now,owners,queued,"guarded"))
            if j is not None:
                if waiting is not None:
                    tx.evict(waiting,rs[waiting])
                    rs[waiting].idx=-1
                    stats["rotations"]+=1
                rs[j].idx=cap
                limit=1 if method=="one" else min(3,len(rs[j].path))
                d,_=select_rows(rs[j].depths(),method,0,limit)
                tx.upload(j,rs[j],d,True)
                waiting=j
                changes.append([cap,j,"select"])
        current=[(i,rs[j]) for i,j in enumerate(owners) if rs[j].path]
        rows=[[i,r.depths(),eligible(r.depths(),masks[i],"path")] for i,r in current]
        ids=[]
        if waiting is not None and len(rs[waiting].sent)<limit:
            guest=rs[waiting]
            d,wanted=select_rows(guest.depths(),method,len(guest.sent),limit)
            if d!=e.window:
                assert tx.available()
                tx.upload(waiting,guest,d,False)
                changes.append([cap,waiting,"reload"])
            width=sum(k for _,_,k in rows)
            if (width or d==3) and width+len(wanted)<=4*cap and tx.available():
                assert d==e.window
                ids=wanted
                current.append((cap,guest))
                rows.append([cap,guest.depths(),len(ids)])
                stats["window_steps"]+=1
        if not any(k for _,_,k in rows):
            if changes:
                events.append([now,changes,None,[],masks,[],elapsed()])
            if masks.count(15)<cap:
                tx.wait()
            else:
                future=[t for t in arrivals if t>now]
                assert future
                sleep(max(0,(min(future)-elapsed())/1000))
            continue
        before=[len(r.sent) for _,r in current]
        stamp,predictions,stopped=fused_step(e,current,rows,ids,stats,elapsed)
        observations.append([ids,predictions])
        end=elapsed()
        for (_,r),cnt in zip(current,before):
            r.sent[cnt:]=[end]*(len(r.sent)-cnt)
        if current[-1][0]==cap:
            stats["early"]+=len(current[-1][1].sent)-before[-1]
            assert len(current[-1][1].sent)<=limit
            if stopped:
                limit=len(current[-1][1].sent)
        events.append([now,changes,None,[],masks,rows,end])
        ticks.append(stamp)
    assert waiting is None
    tx.finish()
    return dict(arm=mode,ms=elapsed(),events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                observations=observations,rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
