"""Interrupt one live stream to admit a waiting, committed-only stream."""
from collections import Counter
import time

from frontier import step
from rotation import eligible,plan
from traffic_reserve import priority

BASE="sany+order@3/path"
MODES=("whole","path","retain","immediate","bridge","pick_retain","pick_bridge")
ARMS=(BASE,)+MODES
TRIGGER=375


def victim(cfg,owners,rs,arrivals,now,queue,paused,mode):
    # All arrivals need four ticks. Only intervene if even the first
    # free slot is forecast too late and immediate admission could help.
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    delay=4*dt+copy
    wait=min((rs[j].limit-len(rs[j].outputs)+3-rs[j].depths()[0])*dt for j in owners)
    if not queue or now-arrivals[queue[0]]>=1250:
        return None
    due=arrivals[queue[0]]+500
    if not now+delay<=due<now+delay+wait:
        return None
    candidates=[]
    for i,j in enumerate(owners):
        r=rs[j]
        left=r.limit-len(r.outputs)
        if (j>=cfg["hot"] and j not in paused and len(r.sent)>=3 and left>2
                and now+4*dt+2*copy<=r.sent[-1]+750):
            prefer=mode.startswith("pick_") and r.depths()[0]==3
            candidates.append((prefer,left,r.sent[-1],-i))
    return -max(candidates)[-1] if candidates else None


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep):
    assert mode in MODES and all(r.depths()==[0] for r in rs)
    cap=cfg["cap"]
    assert e.n==cap==cfg["initial"]==8 and e.width==4
    owners=list(range(cap))
    for j,r in enumerate(rs):
        r.idx=j if j<cap else -1
    waiting=None
    paused=set()
    barrier=set()
    fired=False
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
        q=[j for j,a in enumerate(arrivals) if a<=now and rs[j].path and j not in owners and j!=waiting]
        q.sort(key=lambda j:priority(j,rs,arrivals,now,cfg["tick_ms"],cfg["copy_ms"],"order"))
        if free and waiting is not None:
            q.insert(0,waiting)
        if not free and waiting is None and masks.count(15)==cap:
            slot=victim(cfg,owners,rs,arrivals,now,q,paused,mode)
            if slot is not None:
                free=[slot]
        for i,j in zip(free,q):
            a=owners[i]
            assert a!=j and masks[i]==15
            r=rs[j]
            r.idx=i
            order=[d for _,d in plan("path",[r.depths()])]
            action="enter"
            if rs[a].path:
                assert waiting is None and j not in paused and not r.sent
                waiting=a
                paused.add(a)
                fired=False
                action="swap"
                if mode not in ("whole","path") and rs[a].depths()[0]==3:
                    tx.park(i,a,rs[a])
                    action="park"
            elif j==waiting:
                waiting=None
                action="recover" if tx.in_buffer is None else "admit"
                if mode=="whole":
                    barrier.add(j)
            if action=="admit":
                tx.admit(i,a,j,r,order)
            else:
                tx.switch(i,a,j,rs[a],r,order)
            changes.append([i,j,action])
            rs[a].idx=cap if action=="park" else -1
            owners[i]=j
        if changes:
            masks=tx.masks()
        current=[(i,rs[j]) for i,j in enumerate(owners) if rs[j].path]
        rows=[[i,r.depths(),eligible(r.depths(),masks[i],"page" if owners[i] in barrier else "path")]
              for i,r in current]
        if (waiting is not None and tx.in_buffer==waiting and not fired
                and sum(k for _,_,k in rows)<4*cap
                and (mode=="immediate" or (mode.endswith("bridge") and now-rs[waiting].sent[-1]>=TRIGGER))):
            guest=rs[waiting]
            assert guest.idx==cap and guest.depths()[0]==3
            current.append((cap,guest))
            rows.append([cap,guest.depths(),1])
            fired=True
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
        if current[-1][0]==cap:
            assert len(current[-1][1].sent)==before[-1]+1
        for (_,r),cnt in zip(current,before):
            r.sent[cnt:]=[end]*(len(r.sent)-cnt)
        events.append([now,changes,None,[],masks,rows,end])
        ticks.append(stamp)
    assert waiting is None
    tx.finish()
    return dict(arm=mode,ms=elapsed(),events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
