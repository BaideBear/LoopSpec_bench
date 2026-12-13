"""Rebuild every entry, graph, end-of-chain loan and prepaid live displacement."""
import json
from pathlib import Path
from hashlib import sha256
from collections import Counter
from statistics import mean
import sys

import spend_policy as policy
from spend_study import BATCH,order,sources,HERE
from audit_pool import run
from audit_lease import flow
from audit_cover import gaps
from lease_index import Paths
from traffic import checkpoints,profile
from horizon import arrivals
from test_pool_log import cases,change


def projected(path,k,remaining):
    # Independent projection, no future readout values.
    ds=[v+(i<k) for i,v in enumerate(path)]
    if k==len(path) and len(path)<remaining:
        ds.append(0)
    return tuple(v for v in ds if v!=4)


def payments(d,r):
    s=Paths(d)
    enforced=r["arm"] not in ("rank9","pool")
    limited=r["arm"] in policy.PAID
    seen=set()
    events=[]
    evicted={}
    owe={}
    charged={}
    costs=Counter()
    by_level=Counter()
    reload=Counter()
    pred=iter(r["preds"])
    logs=iter(r["drops"])
    drop=next(logs,None)
    entries=0
    free=paid=0
    for tick,(t,ent,done,moves,rows,end) in enumerate(r["events"],1):
        entries+=len(ent)
        forecast={j:projected(p,k,s.left[j]) for j,l,p,k in rows}
        planned={j:len(s.out[j])+int(k>0 and p[0]==3) for j,l,p,k in rows}
        current={(j,b) for j,l,p,k in rows for b in p[:k]}
        while drop is not None and drop[0]==tick:
            _,j,b,slot,v,h=drop
            assert [v,h,slot] in moves
            assert (j,b) not in current and (j,b) not in evicted
            p=s.p[j]
            retired=len(p)==s.left[j] and b<min(p)
            fee=None
            if not retired:
                if enforced:
                    assert limited and j not in seen and b not in forecast[j]
                    assert h in forecast[v] and planned[v]+forecast[v].index(h)<2
                    assert len(seen)<entries//2
                fee=len(events)
                seen.add(j)
                events.append(dict(tick=tick,victim=j,band=b,for_user=v,target=h,
                    ordinal=planned[v]+forecast[v].index(h)+1 if h in forecast[v] else None,
                    loaded_again=None,read_at=None))
                owe[v,h]=fee
            owe.pop((j,b),None)
            evicted[j,b]=(tick,fee)
            drop=next(logs,None)
        for j,b,slot in moves:
            if (j,b) in evicted:
                earlier,fee=evicted.pop((j,b))
                assert earlier<tick
                if fee is None:
                    if enforced:
                        assert (j,b) in charged and charged.pop((j,b))==earlier
                    free+=1
                else:
                    events[fee]["loaded_again"]=tick
                    paid+=1
                reload[j]+=1
        if not current:
            continue
        ys=iter(next(pred))
        for j,l,p,k in rows:
            assert s.p[j]==p
            if not k:
                continue
            for b in p[:k]:
                if (j,b) in owe:
                    event=events[owe.pop((j,b))]
                    assert tick>event["tick"]
                    event["read_at"]=tick
            previous=s.errors
            remaining=s.left[j]
            s.step(j,[next(ys) for _ in range(k)],end)
            if enforced and s.errors>previous:
                potential=min(p) if len(p)==remaining else 0
                costs[j]+=potential
                by_level[j,remaining]+=potential
                used=0
                for key,(before,fee) in evicted.items():
                    if key[0]==j and fee is None and key not in charged:
                        assert key[1]<potential
                        charged[key]=before
                        used+=1
                assert used<=potential
        assert next(ys,None) is None
    s.check()
    assert drop is None and next(pred,None) is None and entries==40
    assert free+paid==r["reloads"]==sum(reload.values())
    if enforced:
        assert len(events)==len(seen) and len(events)<=(20 if limited else 0)
        assert all(v<=max(0,4-left) for (_,left),v in by_level.items())
        assert all(reload[j]<=costs[j]+int(j in seen) and costs[j]<=3 for j in s.p)
        assert free<=sum(costs.values())
        if policy.LIMIT[r["arm"]]==9:
            assert not r["reloads"] and not r["drops"]
    return dict(live=len(events),live_reload=paid,tail_reload=free,maximum=max(reload.values(),default=0),
        potential=sum(costs.values()) if enforced else None,charges=events,
        first_paid=sum(x["ordinal"]==1 for x in events),same=sum(x["victim"]==x["for_user"] for x in events),
        next_read=sum(x["read_at"]==x["tick"]+1 for x in events))


def inspect(d,r):
    x=run(d,r,policy)
    y=flow(d,r)
    z=payments(d,r)
    assert z["live"]+y["tail"]==x["evictions"]
    users=gaps(d,r)
    assert [u["j"] for u in users if not u["fail"]]==x["passed"]
    new=users[8:]
    initial=d["initial"]
    def judged(g):
        j=g["j"]
        dt=d["cfg"]["tick_ms"]
        wait=x["waits"][j-8]
        t1=(5-initial[j][0])*dt
        t2=(5-initial[j][1])*dt if len(initial[j])>1 else 6*dt
        return wait+t1<=500 and wait+t2<=600
    return dict(**x,**y,**z,users=users,admit_late=sum(v>500 for v in x["waits"]),
                aged=sum(v>=1250 for v in x["waits"]),worst_wait=max(x["waits"]),
                mid=sum(sum(v["wait"]) for v in new),
                second=mean(g["second"] for g in new),
                wrong_pos=sum(judged(g) and g["fail"] in (1,2) for g in new),
                wrong_neg=sum(not judged(g) and g["fail"] not in (1,2) for g in new),
                missed=sum(g["fail"]==1 for g in new))


def audit(root,n):
    seed,offset=BATCH[n]
    d=json.loads((root/f"traffic{n}.json").read_text())
    assert d["status"]=="ok" and d["repeats"]==2 and d["arms"]==order(n)
    assert [(r["rep"],r["arm"]) for r in d["runs"]]==[(i,j) for i in range(2) for j in d["arms"][::1-2*i]]
    c=d["cfg"]
    assert c==dict(seed=seed,cap=8,initial=8,hot=2,pattern="fast",length=1024,backed=True,
                   tick_ms=40.,copy_ms=200/3,n=24,warm=12,horizon_ms=4000,stagger=True,committed=10)
    assert d["arrivals"]==arrivals(seed,48,8,4000)
    assert d["work"]==profile(seed,48,8,2,"fast")[1]
    assert (d["stops"],d["committed_only"])==checkpoints(c)
    assert d["initial"]==[([0] if j in d["committed_only"] else p) for j,p in enumerate(d["pre_drop"])]
    assert len(set(d["inputs"]))==len(set(d["ids"]))==48
    for j,p in enumerate(d["initial"]):
        assert p==sorted(set(p),reverse=True) and len(p)==len(d["candidates"][j])
        assert d["candidates"][j][0]==d["base"][j][-1]
    old=json.loads((root/"traffic90.json").read_text())
    for key in ("cfg","inputs","origins","ids","initial","pre_drop","work","base","reference",
                "arrivals","committed_only","stops","model","cohort","device","candidates","torch","triton"):
        if n==91 or key in ("model","cohort","device","torch","triton"):
            assert d[key]==old[key],key
    plan=json.loads((root/"spend_inputs.json").read_text())[str(n)]
    assert seed==plan["seed"] and offset==plan["offset"]
    assert all(d[key]==plan[key] for key in ("ids","inputs","origins"))
    names={"lease_bench.py","lease_runtime.py","lease_policy.py","pool_memory.py","pool_policy.py",
           "booking.py","mapped_engine.py","admission_forecast.py","horizon.py"}
    for pattern in ("traffic*.py","rotation*.py","frontier*.py","document*.py"):
        names.update(p.name for p in Path(__file__).parent.glob(pattern))
    names.update(sources())
    assert set(d["sources"])==names and d.keys()==old.keys()
    for name,sha in d["sources"].items():
        assert sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==sha,name
    sizes=d["allocation"]
    assert sizes["frames"]==36 and sizes["lanes"]==10 and sizes["rows"]==32
    assert sizes["prefix"]==1192*21120*1024 and sizes["private"]==132*11*64*21120
    assert sizes["states"]==11*64*21120 and sizes["scratch"]==2*133*64*21120
    assert sizes["indices"]==10*64*133*8 and sizes["mapping"]==11*(132*4+16)
    assert d["peak"]>=sizes["live"]
    return dict(runs=len(d["runs"]),outputs=len(d["runs"])*sum(d["work"]),
                samples=[inspect(d,r) for r in d["runs"]])


def mutations(root,n):
    d=json.loads((root/f"traffic{n}.json").read_text())
    count=0
    for r in d["runs"]:
        run(d,r,policy)
        for v,key,replacement in cases(r):
            with change(v,key,replacement):
                try:
                    run(d,r,policy)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["arm"],count,key,replacement))
    return count


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if "--edits" in sys.argv:
        print("Rejected edited records",mutations(root,n))
    else:
        print(json.dumps(audit(root,n),indent=2))
