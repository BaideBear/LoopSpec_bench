"""At most one unpromoted advance. Replan at each full-slot opening."""
from collections import Counter
import time

from booking import ARMS,schedule
from chain_runtime import serve as baseline,select_rows,fused_step
from rotation import eligible,plan


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep):
    assert mode in ARMS and cfg["backed"]
    if mode=="one":
        return baseline(e,tx,rs,cfg,mode,arrivals,clock,sleep)
    cap=cfg["cap"]
    assert e.n==cap==cfg["initial"]==8 and e.width==4
    owners=list(range(cap))
    for j,r in enumerate(rs):
        r.idx=j if j<cap else -1
    waiting=None
    method="serial" if mode=="individual" else "sweep"
    plans=[]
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
        allow=not free and waiting is None and masks.count(15)==cap
        if queued and (free or allow):
            resident=[(rs[j].limit-len(rs[j].outputs),rs[j].depths()[0] if rs[j].path else 0)
                      for j in owners]
            q={j:(arrivals[j],rs[j].depths(),rs[j].sent) for j in queued}
            dispatch,offer=schedule(now,resident,q,cfg,mode,allow)
        else:
            dispatch,offer=[],None
        if free:
            for i,j in zip(free,dispatch):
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
        elif offer is not None:
            assert waiting is None and allow
            j=offer["job"]
            plans.append(offer)
            rs[j].idx=cap
            limit=offer["count"]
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
    return dict(arm=mode,plans=plans,ms=elapsed(),events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                observations=observations,rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
