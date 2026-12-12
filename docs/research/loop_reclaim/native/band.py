"""A waiting R24 checkpoint can execute in the same tick as its future host."""
from collections import Counter
import time

from admission_forecast import first_if_waiting
from frontier import step
from rotation import eligible,plan
from traffic_reserve import priority

BASE=("sany+order@3/path","sany+need@3/path")
MODES=("reserve","prefetch","spare","trim","prefetch_all","spare_all","trim_all")
ARMS=BASE+MODES
PRIMARY="spare"


def select(cfg,rs,arrivals,now,owners,queued,mode):
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    if any(now-arrivals[j]>=1250 for j in queued):
        return None
    trial=now+copy*34/132+dt
    candidates=[j for j in queued if rs[j].depths()[0]==3 and trial<=arrivals[j]+500]
    if not candidates:
        return None
    work=[(rs[j].limit-len(rs[j].outputs),rs[j].depths()[0]) for j in owners]
    delay=min((left+3-d)*dt for left,d in work)
    # Always promote at the next vacancy. A corrected successor could
    # still require all four ticks plus a complete transfer.
    if delay+4*dt+copy>750:
        return None
    if not mode.endswith("_all"):
        q={j:(arrivals[j],rs[j].limit-len(rs[j].outputs),rs[j].depths()[0]) for j in queued}
        _,expected=first_if_waiting(now,dt,copy,work,q)
        candidates=[j for j in candidates if expected[j]>arrivals[j]+500]
    return min(candidates,key=lambda j:(arrivals[j],j),default=None)


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep):
    assert mode in MODES
    cap=cfg["cap"]
    assert e.n==cap==cfg["initial"] and e.width==4
    owners=list(range(cap))
    for j,r in enumerate(rs):
        r.idx=j if j<cap else -1
    waiting=None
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
        queued=[j for j,a in enumerate(arrivals) if a<=now and rs[j].path and j not in owners and j!=waiting]
        if free:
            queued.sort(key=lambda j:priority(j,rs,arrivals,now,cfg["tick_ms"],cfg["copy_ms"],"order"))
            if waiting is not None:
                queued.insert(0,waiting)
            for i,j in zip(free,queued):
                a=owners[i]
                assert not rs[a].path
                r=rs[j]
                r.idx=i
                order=[d for _,d in plan("path",[r.depths()])]
                if j==waiting and mode!="reserve":
                    tx.admit(i,a,j,r,order)
                    changes.append([i,j,"promote"])
                else:
                    tx.switch(i,a,j,rs[a],r,order)
                    changes.append([i,j,"enter"])
                if j==waiting:
                    waiting=None
                rs[a].idx=-1
                owners[i]=j
            masks=tx.masks()
        elif waiting is None and queued and masks.count(15)==cap:
            waiting=select(cfg,rs,arrivals,now,owners,queued,mode)
            if waiting is not None:
                assert not rs[waiting].sent
                if mode!="reserve":
                    rs[waiting].idx=cap
                    tx.stage(waiting,rs[waiting])
                changes.append([cap,waiting,"select"])
        current=[(i,rs[j]) for i,j in enumerate(owners) if rs[j].path]
        rows=[[i,r.depths(),eligible(r.depths(),masks[i],"path")] for i,r in current]
        width=sum(k for _,_,k in rows)
        if (waiting is not None and not rs[waiting].sent and
                mode.startswith(("spare","trim")) and tx.available()):
            if width==cap*4 and mode.startswith("trim"):
                # Defer only the last leaf of a full-width resident. Never
                # skip its oldest input. Prefer a non-protected long stream.
                idx=max((rs[owners[i]].limit-len(rs[owners[i]].outputs),i)
                        for i in range(cap) if owners[i]>=cfg["hot"])[1]
                assert rows[idx][0]==idx and rows[idx][2]==4
                rows[idx][2]-=1
                stats["deferred"]+=1
                width-=1
            if width<4*cap:
                guest=rs[waiting]
                assert guest.depths()[0]==3
                current.append((cap,guest))
                rows.append([cap,guest.depths(),1])
                stats["early"]+=1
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
            assert len(current[-1][1].sent)==1
        events.append([now,changes,None,[],masks,rows,end])
        ticks.append(stamp)
    assert waiting is None
    tx.finish()
    total=elapsed()
    return dict(arm=mode,ms=total,events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
