"""Interleave two different requests in one physical 132-layer slot."""
from collections import Counter
import time

from booking import schedule
from chain_runtime import fused_step
from rotation import eligible,plan

ARMS=("slots","reserve","flat","copy","rename","preload","relay","late")


def serve(e,tx,rs,cfg,mode,arrivals,clock=time.perf_counter,sleep=time.sleep):
    assert mode in ARMS and cfg["backed"] and e.n==cfg["initial"]==cfg["cap"]==8
    owners=list(range(8))
    for j,r in enumerate(rs):
        r.idx=j if j<8 else -1
    binding=None
    events=[]
    stats=Counter()
    observations=[]
    ticks=[]
    e.reset_stats()
    e.window=3
    tx.mode=mode
    tx.reset()
    started=clock()

    def elapsed():
        return (clock()-started)*1000

    while any(r.path for r in rs):
        # A repair was issued just before the previous R0 graph.
        tx.fence()
        now=elapsed()
        masks=tx.masks()
        changes=[]
        free=[i for i,j in enumerate(owners) if not rs[j].path and masks[i]==15]
        queued=[j for j,a in enumerate(arrivals) if a<=now and rs[j].path and j not in owners]
        possible=False
        if binding is not None:
            i,a,b=binding
            assert owners[i]==a and b in queued
            if rs[a].path and rs[a].depths()==[0]:
                assert not rs[b].sent and rs[a].limit==len(rs[a].outputs)+1
                changes.append([i,b,"cancel"])
                if tx.in_buffer is not None:
                    tx.abort(i,a,b)
                rs[b].idx=-1
                binding=None
            else:
                assert not rs[a].path or rs[a].depths()==[3]
                queued.remove(b)
                possible=bool(rs[a].path and tx.in_buffer is not None)
        reserve=binding[0] if binding else None
        may_pick=(not free and not changes and binding is None and mode!="slots" and masks==[15]*8)
        if queued and (free or may_pick):
            resident=[(rs[j].limit-len(rs[j].outputs),rs[j].depths()[0] if rs[j].path else 0)
                      for j in owners]
            q={j:(arrivals[j],rs[j].depths(),rs[j].sent) for j in queued}
            order,_=schedule(now,resident,q,cfg,"slots",False)
        else:
            order=[]
        if may_pick and order and rs[order[0]].depths()[0]==3:
            donors=[(len(rs[j].path),j,i) for i,j in enumerate(owners)
                    if rs[j].limit-len(rs[j].outputs)==len(rs[j].path)
                    and rs[j].depths() in (([3],) if mode=="late" else ([3],[3,2]))]
            if donors:
                _,a,i=min(donors)
                b=order[0]
                binding=(i,a,b)
                changes.append([i,b,"bind"])
        if binding is not None and mode!="reserve":
            i,a,b=binding
            if rs[a].path:
                assert rs[a].depths() in ([3],[3,2])
                if mode=="flat":
                    if rs[a].depths()==[3]:
                        tx.offer(i,a,b,[2,1,0])
                        changes.append([i,b,"flat"])
                else:
                    if tx.in_buffer is None:
                        rs[b].idx=e.n
                        tx.stage(i,a,b,rs[b])
                        changes.append([i,b,"load"])
                    if mode in ("preload","relay","late") and rs[a].depths()==[3]:
                        tx.follow(i,a,b)
                        changes.append([i,b,"follow"])
        if free:
            for i in free:
                if i==reserve:
                    _,a,j=binding
                    assert a==owners[i]
                    binding=None
                    selected=True
                elif order:
                    j=order.pop(0)
                    selected=False
                else:
                    continue
                a=owners[i]
                r=rs[j]
                r.idx=i
                layers=[d for _,d in plan("path",[r.depths()])]
                if selected and tx.in_buffer is not None:
                    tx.admit(i,a,j,r,layers)
                    act="admit"
                else:
                    tx.switch(i,a,j,rs[a],r,layers)
                    act="reserved" if selected else "enter"
                changes.append([i,j,act])
                rs[a].idx=-1
                owners[i]=j
            masks=tx.masks()
        current=[(i,rs[j]) for i,j in enumerate(owners) if rs[j].path]
        rows=[[i,r.depths(),eligible(r.depths(),masks[i],"path")] for i,r in current]
        ids=[]
        if possible and mode in ("copy","rename","relay") and tx.available() and sum(k for _,_,k in rows)<32:
            i,a,j=binding
            assert rs[a].depths()==[3] and not rs[j].sent
            current.append((8,rs[j]))
            rows.append([8,rs[j].depths(),1])
            ids=[0]
        if tx.in_buffer is not None:
            i,a,j=binding
            assert 1 not in rs[a].depths() and owners[i]==a and rs[j].idx==8
        if not any(k for _,_,k in rows):
            if changes:
                events.append([now,changes,None,[],masks,[],elapsed()])
            if masks.count(15)<8:
                tx.wait()
            else:
                future=[t for t in arrivals if t>now]
                assert future
                sleep(max(0,(min(future)-elapsed())/1000))
            continue
        before=[len(r.sent) for _,r in current]
        stamp,predictions,_=fused_step(e,current,rows,ids,stats,elapsed)
        observations.append([ids,predictions])
        end=elapsed()
        for (_,r),cnt in zip(current,before):
            r.sent[cnt:]=[end]*(len(r.sent)-cnt)
        if ids:
            assert len(current[-1][1].sent)==1
            stats["early"]+=1
        events.append([now,changes,None,[],masks,rows,end])
        ticks.append(stamp)
    assert binding is None
    tx.finish()
    return dict(arm=mode,ms=elapsed(),events=events,final=owners,times=[r.sent for r in rs],
                tokens=[r.outputs for r in rs],transfers=tx.results(),stats=dict(stats),
                observations=observations,rows=dict(e.counts),calls=dict(e.calls),heads=ticks,**tx.extra())
