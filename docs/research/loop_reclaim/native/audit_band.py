"""Reconstruct resident owners, optional one-step service, and all movement."""
from collections import defaultdict,deque
from pathlib import Path
from statistics import mean
import json
import sys

from audit_rotation import payload
from audit_traffic import audit_run,p95
from band import BASE,MODES
from relay import MODES as RELAY,JOINT,ISSUE,FIFO
from continuation_report import metric
from traffic import profile,checkpoints


def trace_paths(d,r):
    by_id=defaultdict(deque)
    slots=list(range(8))+[None]
    for _,changes,_,_,masks,rows,_ in r["events"]:
        for i,j,action in changes:
            slots[i]=j
            if i<8 and slots[8]==j:
                slots[8]=None
        for i,p,_ in rows:
            assert slots[i] is not None
            by_id[slots[i]].append(p)
    for j,p in enumerate(d["initial"]):
        assert by_id[j][0]==p
    return by_id


def chain_cost(d,dt,copy):
    # Independent closed form for overlapped upload and recurrent ticks.
    return max(copy*(4+32*i)/132+(5-d-i)*dt for i in range(1,5-d))


def arrival_order(c,at,paths,done,full,now,r,candidate,reservations):
    def key(j):
        if j in reservations:
            return -2,reservations[j]+750,j
        if j==candidate and done[j]==0:
            return (-1.5 if r['arm'] in JOINT+ISSUE else -3),0,j
        d=paths[j][0][0]
        dt,copy=c["tick_ms"],c["copy_ms"]
        deadline=at[j]+500
        if done[j]:
            assert done[j]==1
            deadline=r["times"][j][0]+750
            if r["arm"] not in ("rotate","one_normal"):
                if r["arm"] in FIFO:
                    return -2,deadline,j
                return -2,deadline-chain_cost(d,dt,copy),j
        if now-at[j]>=1250:
            return -1,at[j],j
        remaining=(4-d)*dt
        return (1 if now+copy*(132-32*d)/132+remaining<=deadline else 2),deadline-remaining,j
    return sorted((j for j,a in enumerate(at) if j not in full and a<=now),key=key)


def expected_selection(c,at,w,done,paths,owners,full,now,mode,r,reservations):
    # Replay the unmodified queue with a sorted vacancy list. Ignore future
    # arrivals. Only called when every resident is present and still active.
    dt,copy=c["tick_ms"],c["copy_ms"]
    wait={j for j,a in enumerate(at) if j not in full and a<=now}
    owed={j:r["times"][j][0]+750 for j in wait if done[j]}
    owed.update({j:t+750 for j,t in reservations.items()})
    assert not owed or mode in RELAY and mode!="one_normal"
    if mode.startswith("relay") or mode=="joint_checked":
        slots=sorted(now+(w[j]-done[j]+3-paths[j][0][0])*dt for j in owners)
        by=[due-chain_cost(paths[j][0][0],dt,copy) for j,due in owed.items()]
        by.append(now+750-chain_cost(0,dt,copy))
        assert len(by)<=len(slots)
        for k,due in enumerate(sorted(by)):
            start=max([now+copy*34/132+k*copy]+[slots[u]+(k-u)*copy for u in range(k+1)])
            assert start<=due+1e-6
    eligible={j for j in wait if j not in reservations and not done[j] and paths[j][0][0]==3 and now+copy*34/132+dt<=at[j]+500}
    if not mode.endswith("_all"):
        frees=[now+(w[j]-done[j]+3-paths[j][0][0])*dt for j in owners]
        tx=now
        while wait:
            t=min(frees)
            frees.remove(t)
            def rank(j):
                if j in owed:
                    return -2,owed[j],j
                depth=paths[j][0][0]
                due=at[j]+500-dt*(4-depth)
                if t-at[j]>=1250:
                    return -1,at[j],j
                return (1 if t+copy*(132-32*depth)/132<=due else 2),due,j
            j=min(wait,key=rank)
            wait.remove(j)
            depth=paths[j][0][0]
            start=max(tx,t)
            tx=start+copy
            first=start+copy*(132-32*depth)/132+dt*(4-depth)
            if first<=at[j]+500:
                eligible.discard(j)
            frees.append(max(tx,first+(w[j]-done[j]-1)*dt))
    return min(eligible,key=lambda j:(at[j],j),default=None)


def check_staged(d,r):
    mode=r["arm"]
    multi=mode in RELAY
    assert multi or mode in MODES
    displaced=deque(r['displaced'] if multi else [])
    parked={}
    down_bytes=0
    events=deque(r["transfers"])
    pre=deque(r["prefetch"])
    handoff=deque(r["d2d"])
    paths=trace_paths(d,r)
    c=d["cfg"]
    at=d["arrivals"]
    w=d["work"]
    unit=c["length"]*21120
    owners=list(range(8))
    full=set(owners)
    selected=set()
    early=set()
    postponed=joint=0
    candidate=None
    due=None
    done=[0]*len(w)
    ready=[[0.]*4 for _ in owners]
    last=0.
    total=0
    inside=0
    reservations={}
    skipped=set()
    held={}
    opts={i:(j,op) for i,j,op in r.get("decisions",[])}
    assert len(opts)==len(r.get("decisions",[]))
    if mode in ISSUE:
        assert "decisions" in r
    for idx,(now,changes,pending,offered,masks,rows,end) in enumerate(r["events"]):
        assert pending is None and not offered and last<=now<=end<=r["ms"]
        last=end
        assert len(masks)==8 and all(0<=z<=15 for z in masks)
        if multi and changes and changes[0][2]!='select':
            planned=arrival_order(c,at,paths,done,full,now,r,candidate,reservations)
            assert [b for _,b,_ in changes]==planned[:len(changes)]
        for i,b,action in changes:
            assert 8<=b<len(w) and b not in full and at[b]<=now
            p=paths[b][0]
            if action=="select":
                if candidate in reservations:
                    assert done[candidate]==0 and due<=now+2 and candidate not in held
                    held[candidate]=34*unit+payload(len(d["base"][candidate]),d["initial"][candidate])
                elif candidate is not None:
                    assert multi and candidate in early and done[candidate]==1
                    assert candidate not in parked
                    j,x,start,stop=displaced.popleft()
                    assert candidate==j and now-2<=start<=stop<=r["ms"]+2 and start>=due
                    assert x==payload(len(d["base"][j])+1,paths[j][0])
                    parked[j]=(x,stop)
                    total+=x
                    down_bytes+=x
                assert b not in selected and i==8 and len(changes)==1
                assert p[0]==3 and not done[b] and masks==[15]*8
                assert all(done[j]<w[j] for j in owners)
                assert all(now-a<1250 for j,a in enumerate(at) if j not in full and a<=now)
                assert now+c["copy_ms"]*34/132+c["tick_ms"]<=at[b]+500
                delay=min((w[j]-done[j]+3-paths[j][0][0])*c["tick_ms"] for j in owners)
                assert delay+c["copy_ms"]+4*c["tick_ms"]<=750
                assert b==expected_selection(c,at,w,done,paths,owners,full,now,mode,r,reservations)
                selected.add(b)
                candidate=b
                if mode!="reserve":
                    j,size,due=pre.popleft()
                    assert j==b and now-2<=due<=r["ms"]+2
                    if parked:
                        assert max(t for _,t in parked.values())<=due
                    assert size==34*unit+payload(len(d["base"][b]),p)
                    total+=size
                continue
            a=owners[i]
            assert i<8 and done[a]==w[a] and max(ready[i])<=now+2
            if multi:
                assert action==("promote" if candidate==b else "resume" if done[b] else "enter")
            else:
                assert action in ("enter","promote") and (candidate is None or candidate==b)
            partial=action=="promote"
            assert partial==(candidate==b and mode!="reserve")
            if partial:
                slot,j,size=handoff.popleft()
                assert (slot,j)==(i,b) and size==34*unit+133*64*21120
                assert done[b]==int(b in early)
                inside+=size
            elif action=="resume":
                assert b in parked and done[b]==1
            else:
                assert done[b]==0
            def first_use(k):
                return next((z for z,v in enumerate(p) if v<=k),len(p))
            order=sorted(range(3 if partial else 4),key=first_use)
            for k in [-1]+order:
                slot,src,dst,band,offer,down,up,released,loaded=events.popleft()
                assert (slot,src,dst,band)==(i,a,b,k) and not offer and not down
                assert now-2<=released<=loaded<=r["ms"]+2
                if k<0:
                    if partial:
                        assert up==2*unit and released>=due
                        ready[i][3]=loaded
                    else:
                        assert up==4*unit+payload(len(d["base"][b])+done[b],p)
                        if action=="resume":
                            assert up-4*unit==parked[b][0] and loaded>=parked[b][1]
                else:
                    assert up==32*unit
                    ready[i][k]=loaded
                total+=up
            reservations.pop(b,None)
            full.add(b)
            owners[i]=b
            if candidate==b:
                candidate=None
                due=None
        width=sum(k for _,_,k in rows)
        assert width<=32 and len(set(i for i,_,_ in rows))==len(rows)
        has_early=any(i==8 for i,_,_ in rows)
        if rows:
            assert width and {i for i,_,_ in rows if i<8}=={i for i,j in enumerate(owners) if done[j]<w[j]}
        simultaneous=any(op=="resume" for _,_,op in changes)
        if has_early and simultaneous:
            joint+=1
        if "decisions" in r:
            assert mode in FIFO
            action=opts.pop(idx,None)
            if action is not None:
                j,kind=action
                assert j==candidate and j not in reservations and not done[j]
                assert due<=now+2 and width and width-int(has_early)<32
                expected="verify"
                if mode=="ticket" or (mode=="on_admit" and simultaneous):
                    expected="reserve"
                    reservations[j]=end
                elif mode=="next_graph" and simultaneous and j not in skipped:
                    expected="delay"
                    skipped.add(j)
                assert kind==expected
            assert has_early==(action is not None and action[1]=="verify")
            if (candidate is not None and not done[candidate] and candidate not in reservations
                    and width and width<32 and due<now-2):
                assert action is not None
        cut=0
        for i,p,k in rows:
            if i==8:
                assert (multi or mode.startswith(("spare","trim"))) and candidate is not None
                b=candidate
                assert b not in early and due<=now+2 and k==1 and p[0]==3
                early.add(b)
            else:
                b=owners[i]
                allow=next((z for z,x in enumerate(p) if not (masks[i]>>x)&1),len(p))
                if k!=allow:
                    assert mode.startswith("trim") and b>=c["hot"] and has_early
                    assert (k,allow,width)==(3,4,32)
                    cut+=1
                assert all(ready[i][x]<=end+2 for x in p[:k])
            assert p==paths[b].popleft()
            assert p==sorted(set(p),reverse=True) and p[0]<=3 and p[-1]>=0
            assert done[b]+len(p)<=w[b]
            emitted=0
            while done[b]<w[b] and r["times"][b][done[b]]<=end:
                assert r["times"][b][done[b]]==end
                emitted+=1
                done[b]+=1
            assert emitted==int(3 in p[:k]) and (i!=8 or emitted==1)
            if not k:
                assert p==paths[b][0]
        assert cut<=1
        postponed+=cut
    assert not opts and not reservations
    assert r["stats"].get("clean_reuse",0)==len(held)
    if mode in JOINT+ISSUE:
        assert joint==r["stats"].get("joint",0)
    assert not displaced and not events and not pre and not handoff and candidate is None
    assert not any(paths.values()) and done==w and owners==r["final"]
    assert full==set(range(len(w)))
    assert len(early)==r["stats"].get("early",0) and postponed==r["stats"].get("deferred",0)
    # A displaced visitor requires an extra 34-plane upload and a
    # round trip for its live, updated tail. Count both from the log.
    expected=sum(132*unit+payload(len(d["base"][b]),d["initial"][b]) for b in range(8,len(w)))
    extra=len(parked)*34*unit+2*down_bytes+sum(held.values())
    assert total==expected+extra and len(parked)+len(held)==r["stats"].get("rotations",0)
    return dict(**(dict(rotated=sorted([*parked,*held]),tail_down_bytes=down_bytes,extra_bytes=extra) if multi else {}),
                staged=sorted(selected),advanced=sorted(early),deferred=postponed,
                d2d_bytes=inside,host_bytes=total)


def run(d,r):
    name=r["arm"]
    assert r["checked"] and r["match"] and len(r["times"])==len(d["work"])==len(r["tokens"])
    xs=[]
    for j,(ts,tokens) in enumerate(zip(r["times"],r["tokens"],strict=True)):
        base=d["base"][j]
        assert ts==sorted(ts) and d["arrivals"][j]<ts[0]<=ts[-1]<=r["ms"]
        assert len(ts)==d["work"][j] and len(tokens)==len(base)+len(ts)
        assert tokens==d["reference"][j][:len(tokens)] and tokens[:len(base)]==base
        xs.append(metric(ts,d["arrivals"][j]))
    if name in BASE:
        proof=audit_run(d,r)
        detail=dict(host_bytes=proof["up"]+proof["down"],d2d_bytes=0,advanced=[],staged=[],deferred=0)
    else:
        detail=check_staged(d,r)
        ticks=[(now,rows,end) for now,_,_,_,_,rows,end in r["events"] if rows]
        n=len(ticks)
        issued=pre=calls=0
        for (now,rows,end),head,(a,b) in zip(ticks,r["heads"],r["read_events"],strict=True):
            assert now<=head<=end and now-2<=a<=b<=end+2
            issued+=sum(k for _,_,k in rows)
            z=sum(p[:k].count(0) for _,p,k in rows)
            pre+=z
            calls+=int(z>0)
        assert r["rows"]==dict(pre=pre,core=2*issued,head=issued)
        assert r["calls"]==dict(pre=calls,core=2*n,head=n)
        assert 2*(issued+sum(map(sum,d["initial"])))==8*sum(d["work"])+r["stats"].get("waste",0)
    detail.update(ms=r["ms"],avg=mean(x["finish"] for x in xs),
                  passed=sum(x["passed"] for x in xs),times=[x["passed"] for x in xs],
                  transferred=len(r["transfers"]),ticks=len(r["heads"]),
                  max_step=max(t[-1]-t[0] for t in r["events"] if t[5]),
                  over1250=sum(x["first"]>1250 for x in xs[8:]))
    for group,items in (("hot",xs[:2]),("old",xs[2:8]),("new",xs[8:])):
        for k in ("first","second","finish","worst","passed","late_first","late12"):
            op=sum if k in ("passed","late_first","late12") else mean
            detail[group+"_"+k]=op(x[k] for x in items)
        detail[group+"_p95"]=p95([x["finish"] for x in items])
    if len(xs)==48:
        detail["middle"]=sum(x["passed"] for x in xs[16:40])
        detail["span"]=d["arrivals"][39]-d["arrivals"][15]
    return detail


def audit(path):
    d=json.loads(path.read_text())
    assert d["status"]=="ok" and len(d["arms"])==len(set(d["arms"]))
    c=d["cfg"]
    n=2*c["n"]
    assert n==len(set(d["inputs"]))==len(set(d["ids"]))
    times,w=profile(c["seed"],n,c["initial"],c["hot"],c["pattern"])
    if "horizon_ms" in c:
        from horizon import arrivals
        times=arrivals(c["seed"],n,c["initial"],c["horizon_ms"])
    assert (times,w)==(d["arrivals"],d["work"])
    stops,drop=checkpoints(c)
    assert stops==d["stops"] and drop==d["committed_only"]
    assert d["initial"]==[([0] if j in drop else p) for j,p in enumerate(d["pre_drop"])]
    a=d["allocation"]
    assert c["cap"]==c["initial"]==a["slots"]==8 and a["rows"]==32 and a["logical"]==9
    assert a["final_band"]==34*c["length"]*21120
    assert a["prefix"]==(132*8+34)*c["length"]*21120
    assert a["private"]==10*64*132*21120 and a["extra_tail"]==133*64*21120
    assert d["peak"]>=a["live"]>=a["private"]+a["prefix"]
    groups=defaultdict(list)
    schedule=[(rep,k) for rep in range(d["repeats"]) for k in (d["arms"] if rep%2==0 else d["arms"][::-1])]
    assert schedule==[(r["rep"],r["arm"]) for r in d["runs"]]
    for r in d["runs"]:
        groups[r["arm"]].append(run(d,r))
    exact={v["host_bytes"]-v.get("extra_bytes",0) for k,rows in groups.items() if k!=BASE[1] for v in rows}
    assert len(exact)==1
    return dict(runs=len(schedule),outputs=len(schedule)*sum(w),host_bytes_once=exact.pop(),arms=groups)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
