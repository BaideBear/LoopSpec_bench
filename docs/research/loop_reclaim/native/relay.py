"""Multiple first deliveries per temporary band. One full admission per stream."""
from collections import Counter
import time

from admission_forecast import first_if_waiting
from band import BASE
from frontier import step
from rotation import eligible,plan
from traffic_reserve import priority

# one_normal, spare, rotate, protect isolate independent effects of reusing
# the buffer and priority at full admission. Only the last two modes forecast
# joint second-token feasibility. relay_all omits the no-action forecast.
ORIGINAL=("one_normal","rotate","protect","relay","relay_all")
JOINT=("joint","joint_fifo","joint_checked")
# Only the point at which a prefetched R24 root is evaluated changes.
# "ticket" can rotate untouched snapshots. It never fakes an output.
ISSUE=("next_graph","on_admit","ticket")
FIFO=("joint_fifo",)+ISSUE
MODES=ORIGINAL+JOINT+ISSUE
STUDY=BASE+("prefetch","spare")+ORIGINAL
ARMS=STUDY+JOINT+ISSUE
TEST=BASE+("spare","protect","relay")+JOINT
PRIMARY="relay"


def latency(depth,dt,copy):
    # Normal admission, root-first restoration of 4 boundary planes plus
    # 32 per step. Each step waits for its own KV and the previous step.
    cost=0.
    for k in range(1,5-depth):
        cost=max(cost,copy*(4+32*k)/132)+dt
    return cost


def fits(now,dt,copy,work,debts):
    # Reserve a distinct next vacancy for each staged requester. Serialize
    # copies. Charge even the buffered request as a full restore, since
    # it too might be displaced later. A new successor may reset to R0.
    free=sorted(now+(left+3-d)*dt for left,d in work)
    demands=[(deadline-latency(d,dt,copy),j) for j,(deadline,d) in debts.items()]
    demands.append((now+750-latency(0,dt,copy),-1))
    if len(demands)>len(free):
        return False
    link=now+copy*34/132
    for slot,(by,_) in zip(free,sorted(demands)):
        start=max(slot,link)
        if start>by:
            return False
        link=start+copy
    return True


def select(cfg,rs,arrivals,now,owners,queued,mode,reserved=None):
    reserved=reserved or {}
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    if any(now-arrivals[j]>=1250 for j in queued):
        return None
    candidates=[j for j in queued if j not in reserved and not rs[j].sent and rs[j].depths()[0]==3
                and now+copy*34/132+dt<=arrivals[j]+500]
    if not candidates:
        return None
    work=[(rs[j].limit-len(rs[j].outputs),rs[j].depths()[0]) for j in owners]
    # Common check from spare. Do not extend an empty waiting list earlier
    # simply because this scheduler allows more than one return.
    if min((left+3-d)*dt for left,d in work)+copy+4*dt>750:
        return None
    debts={j:(rs[j].sent[0]+750,rs[j].depths()[0]) for j in queued if rs[j].sent}
    # A ticket reserves queue position only. The waiting-time estimator
    # sees the actual (unchanged) remaining work and loop depth.
    debts.update({j:(reserved[j]+750,rs[j].depths()[0]) for j in queued if j in reserved})
    if mode=="one_normal" and debts:
        return None
    if (mode.startswith("relay") or mode=="joint_checked") and not fits(now,dt,copy,work,debts):
        return None
    if mode!="relay_all":
        q={j:(arrivals[j],rs[j].limit-len(rs[j].outputs),rs[j].depths()[0]) for j in queued}
        _,expected=first_if_waiting(now,dt,copy,work,q,{j:b for j,(b,_) in debts.items()})
        candidates=[j for j in candidates if expected[j]>arrivals[j]+500]
    return min(candidates,key=lambda j:(arrivals[j],j),default=None)


def rank(j,rs,arrivals,now,cfg,mode,reserved=None):
    if reserved and j in reserved:
        return -2,reserved[j]+750,j
    r=rs[j]
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    if not r.sent:
        return priority(j,rs,arrivals,now,dt,copy,"order")
    assert len(r.sent)==1
    due=r.sent[0]+750
    d=r.depths()[0]
    if mode in ("rotate","one_normal"):
        # Ordinary order, treating the second deadline exactly like a first.
        if now-arrivals[j]>=1250:
            return -1,arrivals[j],j
        by=due-(4-d)*dt
        return (1 if now+copy*(132-32*d)/132<=by else 2),by,j
    if mode in FIFO:
        return -2,due,j
    return -2,due-latency(d,dt,copy),j


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep):
    assert mode in MODES
    cap=cfg["cap"]
    assert e.n==cap==cfg["initial"]==8 and e.width==4
    owners=list(range(cap))
    for j,r in enumerate(rs):
        r.idx=j if j<cap else -1
    waiting=None
    reserved={}
    delayed=set()
    decisions=[]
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
            queued.sort(key=lambda j:rank(j,rs,arrivals,now,cfg,mode,reserved))
            # A prefetched but unserved root still has an executable band.
            # With joint admission, first restore earlier promises in the
            # normal slots. Leave this root eligible on the same graph tick.
            if waiting is not None and waiting not in reserved and not rs[waiting].sent:
                queued.remove(waiting)
                ahead=sum(bool(rs[j].sent) or j in reserved for j in queued) if mode in JOINT+ISSUE else 0
                queued.insert(ahead,waiting)
            for i,j in zip(free,queued):
                a=owners[i]
                assert not rs[a].path
                r=rs[j]
                r.idx=i
                order=[d for _,d in plan("path",[r.depths()])]
                if j==waiting:
                    tx.admit(i,a,j,r,order)
                    changes.append([i,j,"promote"])
                    waiting=None
                else:
                    tx.switch(i,a,j,rs[a],r,order)
                    changes.append([i,j,"resume" if r.sent else "enter"])
                reserved.pop(j,None)
                rs[a].idx=-1
                owners[i]=j
            masks=tx.masks()
        elif queued and masks.count(15)==cap and (waiting is None or rs[waiting].sent or waiting in reserved):
            j=select(cfg,rs,arrivals,now,owners,queued,mode,reserved)
            if j is not None:
                if waiting is not None:
                    if waiting in reserved:
                        # This prefetch was never executed. Host state is
                        # still current, so it needs no device-to-host copy.
                        assert not rs[waiting].sent and tx.in_buffer==waiting and tx.available()
                        tx.in_buffer=None
                        stats["clean_reuse"]+=1
                    else:
                        tx.displace(waiting,rs[waiting])
                    rs[waiting].idx=-1
                    stats["rotations"]+=1
                rs[j].idx=cap
                tx.stage(j,rs[j])
                waiting=j
                changes.append([cap,j,"select"])
        current=[(i,rs[j]) for i,j in enumerate(owners) if rs[j].path]
        rows=[[i,r.depths(),eligible(r.depths(),masks[i],"path")] for i,r in current]
        mark=None
        if (waiting is not None and waiting not in reserved and not rs[waiting].sent and
                sum(k for _,_,k in rows)<4*cap and tx.available()):
            guest=rs[waiting]
            assert guest.depths()[0]==3
            conflict=any(action=="resume" for _,_,action in changes)
            action="verify"
            if mode=="ticket" or (mode=="on_admit" and conflict):
                action="reserve"
            elif mode=="next_graph" and conflict and waiting not in delayed:
                action="delay"
            # A ticket or a deferral must correspond to a real compute
            # tick, never to a spin or a wait on the copy stream.
            if action=="verify" or any(k for _,_,k in rows):
                if mode in FIFO:
                    decisions.append([len(events),waiting,action])
                if action=="reserve":
                    mark=waiting
                elif action=="delay":
                    delayed.add(waiting)
                else:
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
        if current[-1][0]==cap and any(action=="resume" for _,_,action in changes):
            stats["joint"]+=1
        before=[len(r.sent) for _,r in current]
        stamp=step(e,[r for _,r in current],[k for _,_,k in rows],stats,elapsed)
        end=elapsed()
        if mark is not None:
            reserved[mark]=end
        for (_,r),cnt in zip(current,before):
            r.sent[cnt:]=[end]*(len(r.sent)-cnt)
        if current[-1][0]==cap:
            assert len(current[-1][1].sent)==1
        events.append([now,changes,None,[],masks,rows,end])
        ticks.append(stamp)
    assert waiting is None and not reserved
    tx.finish()
    total=elapsed()
    return dict(arm=mode,ms=total,events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                **(dict(decisions=decisions) if mode in FIFO else {}),
                rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
