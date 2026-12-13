"""Freeze the 67/68 event loop with a common first-output ablation for guarded."""
from collections import Counter
import time

from frontier import step
from rotation import eligible,plan
from traffic_reserve import priority
from window import choose,MODES


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep,*,one=False):
    assert mode in MODES and cfg["backed"]
    cap=cfg["cap"]
    assert e.n==cap==cfg["initial"]==8 and e.width==4
    owners=list(range(cap))
    for j,r in enumerate(rs):
        r.idx=j if j<cap else -1
    waiting=None
    limit=1 if one or mode=="first" else 3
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
                order=[d for _,d in plan("path",[r.depths()])]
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
        elif queued and masks.count(15)==cap and (waiting is None or rs[waiting].sent):
            j=choose(cfg,rs,arrivals,now,owners,queued,mode)
            if j is not None:
                if waiting is not None:
                    tx.evict(waiting,rs[waiting])
                    rs[waiting].idx=-1
                    stats["rotations"]+=1
                rs[j].idx=cap
                tx.load_band(j,rs[j],True)
                waiting=j
                changes.append([cap,j,"select"])
        current=[(i,rs[j]) for i,j in enumerate(owners) if rs[j].path]
        rows=[[i,r.depths(),eligible(r.depths(),masks[i],"path")] for i,r in current]
        if waiting is not None and len(rs[waiting].sent)<limit:
            guest=rs[waiting]
            if guest.depths()[0]!=e.window:
                assert tx.available()
                tx.load_band(waiting,guest,False)
                changes.append([cap,waiting,"reload"])
            if sum(k for _,_,k in rows)<4*cap and tx.available():
                assert guest.depths()[0]==e.window
                current.append((cap,guest))
                rows.append([cap,guest.depths(),1])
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
        stamp=step(e,[r for _,r in current],[k for _,_,k in rows],stats,elapsed)
        end=elapsed()
        for (_,r),cnt in zip(current,before):
            r.sent[cnt:]=[end]*(len(r.sent)-cnt)
        if current[-1][0]==cap:
            stats["early"]+=len(current[-1][1].sent)-before[-1]
            assert len(current[-1][1].sent)<=limit
        events.append([now,changes,None,[],masks,rows,end])
        ticks.append(stamp)
    assert waiting is None
    tx.finish()
    return dict(arm=mode,ms=elapsed(),events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
