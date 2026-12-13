"""Replay online preemptions, per-slot provenance and transfer accounting on n33."""
from collections import defaultdict,deque
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_rotation import payload
from audit_band import run as ordinary
from audit_traffic import p95
from continuation_report import metric
from horizon import arrivals
from traffic import profile,checkpoints
from suspend import ARMS,BASE


def timelines(d,r):
    paths=[deque() for _ in d["work"]]
    slots=list(range(8))+[None]
    for _,changes,_,_,_,rows,_ in r["events"]:
        for i,j,what in changes:
            if what=="park":
                slots[8]=slots[i]
            if what=="admit":
                assert slots[8]==j
                slots[8]=None
            slots[i]=j
        for i,p,_ in rows:
            paths[slots[i]].append(p)
    assert slots[8] is None and all(q[0]==[0] for q in paths)
    return paths


def replay(d,r):
    cfg=d["cfg"]
    unit=21120*cfg["length"]
    side=34*unit+133*64*21120
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    mode=r["arm"]
    a,w,t=d["arrivals"],d["work"],r["times"]
    base=list(map(len,d["base"]))
    paths=timelines(d,r)
    owners=list(range(8))
    done=[0]*len(w)
    ready=[[0]*4 for _ in owners]
    seen=[15]*8
    xfers=deque(r["transfers"])
    outbound=deque(r["parked"])
    inbound=deque(r["d2d"])
    started=set(owners)
    recovered=set()
    checks={}
    wait=None
    visible=0.
    last_ready=0.
    for now,changes,pending,offers,masks,rows,end in r["events"]:
        assert visible<=now<=end<=r["ms"] and pending is None and not offers
        visible=end
        waiting=[j for j,at in enumerate(a) if at<=now and j not in started]
        def rank(j):
            if now-a[j]>=1250:
                return -1,a[j],j
            return int(now+copy+4*dt>a[j]+500),a[j],j
        waiting.sort(key=rank)
        if wait is not None:
            waiting.insert(0,wait)
        for i,b,action in changes:
            old=owners[i]
            assert b==waiting.pop(0) and a[b]<=now and b not in owners
            live=done[old]<w[old]
            admit=action=="admit"
            if live:
                assert wait is None and len(changes)==1 and action in ("park","swap")
                assert all(done[j]<w[j] for j in owners)
                assert now-a[b]<1250
                latest=a[b]+500-copy-4*dt
                assert now<=latest+1e-6
                assert min(now+(w[j]-done[j]+3-paths[j][0][0])*dt for j in owners)>latest-1e-6
                options=[]
                for s,j in enumerate(owners):
                    if j<2 or j in checks or done[j]<3 or w[j]-done[j]<3:
                        continue
                    previous=t[j][done[j]-1]
                    if previous+750<now+2*copy+4*dt:
                        continue
                    pref=mode.startswith("pick_") and paths[j][0][0]==3
                    options.append((pref,w[j]-done[j],previous,-s))
                assert i==-max(options)[-1]
                wait=old
                p=paths[old][0]
                keep=p[0]==3 and mode not in ("whole","path")
                assert (action=="park")==keep
                checks[old]=dict(id=old,guest=b,at=now,prior=t[old][done[old]-1],
                                 depth=p[0],held=keep,confirm=None,position=done[old])
                if keep:
                    s,j,size,start,stop=outbound.popleft()
                    assert [s,j,size]==[i,old,side] and now-2<=start<=stop<=r["ms"]+2
                    checks[old]["park_ms"]=stop-start
            if b==wait:
                assert not live and b in checks and b not in recovered
                item=checks[b]
                assert action==("admit" if item["held"] else "recover")
                item.update(return_ms=now,next_ms=t[b][done[b]],successor=paths[b][0][0])
                if admit:
                    assert inbound.popleft()==[i,b,side]
                recovered.add(b)
                wait=None
            else:
                assert b not in started and action in ("enter","park","swap")
                started.add(b)
            # Reconstruct the path-dependent restore order using first use.
            path=paths[b][0]
            order=sorted(range(4),key=lambda k:next((z for z,y in enumerate(path) if y<=k),len(path)))
            down_tail=payload(base[old]+done[old],paths[old][0]) if action=="swap" else 0
            up_tail=0 if admit else payload(base[b]+done[b],path)
            spill=live and old<8 and not cfg["backed"]
            seen[i]=0
            for k in [-1]+[k for k in order if not admit or k!=3]:
                s,x,y,h,offer,down,up,released,into=xfers.popleft()
                assert (s,x,y,h,offer)==(i,old,b,k,False)
                assert down==(4 if k==-1 else 32)*unit*spill+(down_tail if k==-1 else 0)
                assert up==((2 if admit else 4)*unit+up_tail if k==-1 else 32*unit)
                assert now-2<=released<=into<=r["ms"]+2 and last_ready<=into
                last_ready=into
                if k!=-1 or admit:
                    ready[i][3 if k==-1 else k]=into
            owners[i]=b
        for i,m in enumerate(masks):
            assert 0<=m<=15 and seen[i]&m==seen[i]
            for k in range(4):
                if m>>k&1:
                    assert ready[i][k]<=end+2
        seen=masks[:]
        if not rows:
            continue
        expected=[i for i,j in enumerate(owners) if done[j]<w[j]]
        total=sum(k for i,p,k in rows if i<8)
        assert total<=32
        if wait is not None:
            state=checks[wait]
            due=mode=="immediate" or (mode.endswith("bridge") and now-state["prior"]>=375)
            if state["held"] and state["confirm"] is None and due and total<32:
                expected.append(8)
        assert [i for i,p,k in rows]==expected
        for i,p,k in rows:
            j=owners[i] if i<8 else wait
            assert p==paths[j].popleft() and p==sorted(p,reverse=True)
            assert 0<=min(p)<=max(p)<=3 and 1<=len(p)<=min(4,w[j]-done[j])
            if i<8:
                legal=next((z for z,v in enumerate(p) if not masks[i]>>v&1),len(p))
                if j in recovered and mode=="whole" and masks[i]!=15:
                    legal=0
                assert k==legal
            else:
                assert k==1 and p[0]==3 and t[j][done[j]]==end
                checks[j]["confirm"]=end
            count=0
            while done[j]<w[j] and t[j][done[j]]==end:
                count+=1
                done[j]+=1
            assert int(3 in p[:k])<=count<=p[:k].count(3)
            if not k:
                assert paths[j][0]==p
    assert not xfers and not outbound and not inbound and wait is None
    assert owners==r["final"] and done==w and not any(paths) and set(checks)==recovered
    assert sum(item["confirm"] is not None for item in checks.values())==r["stats"].get("early",0)
    for j,item in checks.items():
        gaps=[item["prior"]]+([item["confirm"]] if item["confirm"] is not None else [])+[item["next_ms"]]
        item["gap_ms"]=max(b-a for a,b in zip(gaps,gaps[1:]))
        item["late"]=int(item["gap_ms"]>750)
        item["span_ms"]=gaps[-1]-gaps[0]
    return list(checks.values())


def run(d,r):
    assert r["checked"] and r["match"]
    if r["arm"]==BASE:
        ordinary(d,r)
        checks=[]
    else:
        checks=replay(d,r)
    xs=[]
    for j,(ts,tokens) in enumerate(zip(r["times"],r["tokens"],strict=True)):
        base=d["base"][j]
        assert ts==sorted(ts) and d["arrivals"][j]<ts[0]<=ts[-1]<=r["ms"]
        assert len(ts)==d["work"][j] and len(tokens)==len(base)+len(ts)
        assert tokens==d["reference"][j][:len(tokens)] and tokens[:len(base)]==base
        xs.append(metric(ts,d["arrivals"][j]))
    assert len(xs)==len(d["work"])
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
    assert 2*issued==8*sum(d["work"])+r["stats"].get("waste",0)
    return dict(ms=r["ms"],rep=r["rep"],pauses=checks,
                host=sum(x[5]+x[6] for x in r["transfers"]),
                d2d=sum(x[2] for k in ("parked","d2d") for x in r.get(k,[])),
                passed=[j for j,x in enumerate(xs) if x["passed"]],
                late_first=[j for j,x in enumerate(xs) if x["late_first"]],
                late_gap=[j for j,x in enumerate(xs) if x["worst"]>750],
                p95_gap=p95([x["worst"] for x in xs]),
                p95_finish=p95([x["finish"] for x in xs[8:]]),
                old_finish=mean(x["finish"] for x in xs[:8]),
                admissions=[j for _,cs,_,_,_,_,_ in r["events"] for i,j,*_ in cs])


def audit(path):
    d=json.loads(path.read_text())
    assert d["status"]=="ok" and tuple(d["arms"])==ARMS
    c=d["cfg"]
    n=2*c["n"]
    assert n==len(set(d["inputs"]))==len(set(d["ids"]))
    _,w=profile(c["seed"],n,c["initial"],c["hot"],c["pattern"])
    assert c["committed"]==n-8 and d["work"]==w
    assert d["arrivals"]==arrivals(c["seed"],n,8,c["horizon_ms"])
    assert d["stops"]==checkpoints(c)[0] and d["committed_only"]==list(range(n))
    assert d["initial"]==[[0]]*n
    for name,digest in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest,name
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
    return dict(runs=len(schedule),outputs=len(schedule)*sum(w),arms=groups)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
