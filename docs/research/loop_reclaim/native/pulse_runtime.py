"""Continuous arrivals, a bounded row scheduler and asynchronous band reloading."""
from collections import Counter
from time import perf_counter,sleep

from pool_policy import LANES
from eot_policy import Cache,admissions,advance


def serve(e,tx,rs,cfg,mode,at):
    active=list(range(8))
    pending=set(range(8,len(rs)))
    for j,r in enumerate(rs):
        r.idx=j if j<8 else -1
    cache=Cache(mode)
    events=[]
    stats=Counter()
    preds=[]
    tx.reset()
    e.reset_stats()
    t0=perf_counter()
    def elapsed():
        return (perf_counter()-t0)*1000
    while active or pending:
        for j in active[:]:
            if not rs[j].path:
                cache.retire(j)
                active.remove(j)
        now=elapsed()
        queue=[j for j in sorted(pending) if at[j]<=now]
        paths={j:rs[j].depths() for j in active+queue}
        left={j:rs[j].limit-len(rs[j].outputs) for j in active+queue}
        selected=admissions(mode,now,active,paths,left,queue,at,cfg)
        free=sorted(set(range(LANES))-{rs[j].idx for j in active})
        for j,lane in zip(selected,free[:len(selected)],strict=True):
            rs[j].idx=lane
            tx.enter(j,rs[j])
            pending.remove(j)
            active.append(j)
        if not active:
            if pending:
                sleep(max(0.,(min(at[j] for j in pending)-elapsed())/1000))
            continue
        done=tx.ready()
        masks=cache.ready(active,done)
        counts=cache.allocate(active,paths,masks)
        marked=[j for j in active if rs[j].stop]
        moves=cache.plan(active,paths,left,counts,done,marked)
        rows=[[j,rs[j].idx,paths[j],counts[j]] for j in active]
        tx.boundary(now,rows,marked,left,at,len(queue)>len(selected))
        for move in moves:
            tx.push(*move)
        assert cache.serial==len(tx.events) and len(events)<2048
        if not any(counts.values()):
            tx.wait()
            events.append([now,selected,done,moves,rows,elapsed(),marked])
            continue
        tx.publish(rows,cache)
        prior=[len(rs[j].sent) for j in active]
        advance(e,[rs[j] for j in active],[counts[j] for j in active],stats,clock=elapsed)
        end=elapsed()
        for j,n in zip(active,prior,strict=True):
            rs[j].sent[n:]=[end]*(len(rs[j].sent)-n)
        preds.append(e.predictions)
        events.append([now,selected,done,moves,rows,end,marked])
    tx.finish()
    return dict(arm=mode,origin=t0,ms=elapsed(),events=events,stats=dict(stats),drops=cache.drops,
                reloads=cache.repeats,transfers=tx.results(),times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],preds=preds,rows=dict(e.counts),
                packs=dict(e.packs),calls=dict(e.calls))
