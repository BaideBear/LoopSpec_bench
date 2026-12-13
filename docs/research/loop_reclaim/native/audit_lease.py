"""Reconstruct each active loan, its first actual use and any invalidating rejection."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from statistics import mean

import lease_policy as policy
from lease_policy import ARMS
from lease_index import Paths
from audit_pool import run
from audit_rotation import p95
from horizon import arrivals
from traffic import checkpoints,profile

SCHEDULE={88:(141,0),89:(147,3),90:(148,6)}


def flow(d,r):
    s=Paths(d)
    rejected=[0]*48
    dropped={}
    drops=iter(r["drops"])
    nxt=next(drops,None)
    corrected=reloads=loans=retired=0
    ten=set()
    started=set()
    verified=set()
    emitted=0
    entered={}
    begun={}
    pred=iter(r["preds"])
    fast=0
    # True only for methods that promise never to evict live future work.
    strict=r["arm"] in ("lease","both","guard_both")
    for tick,(t,ent,done,moves,rows,end) in enumerate(r["events"],1):
        for j in ent:
            entered[j]=t
        last=rows[-1][0] if len(rows)==10 else None
        if last is not None:
            ten.add(last)
        while nxt is not None and nxt[0]==tick:
            _,j,b,slot,v,w=nxt
            p=s.p[j]
            safe=len(p)==s.left[j] and all(h>b for h in p)
            if strict:
                assert safe
            assert [v,w,slot] in moves and (j,b) not in dropped
            loans+=1
            retired+=int(safe)
            dropped[j,b]=(tick,rejected[j])
            nxt=next(drops,None)
        for j,b,slot in moves:
            if (j,b) in dropped:
                old,rev=dropped.pop((j,b))
                assert tick>old
                reloads+=1
                corrected+=int(rejected[j]>rev)
                fast+=int(tick-old<=2)
                if strict:
                    assert rejected[j]>rev
        if not any(k for j,l,p,k in rows):
            continue
        ys=iter(next(pred))
        for j,l,p,k in rows:
            assert p==s.p[j]
            if not k:
                continue
            if j>=8:
                begun.setdefault(j,t)
            old=s.errors
            s.step(j,[next(ys) for _ in range(k)],end)
            rejected[j]+=int(s.errors>old)
            if j==last:
                started.add(j)
                if p[0]==3:
                    verified.add(j)
                    emitted+=1
        assert next(ys,None) is None
    s.check()
    assert nxt is None and next(pred,None) is None
    assert reloads==r["reloads"] and len(dropped)==loans-reloads
    assert set(entered)==set(begun)==set(range(8,48))
    at=d["arrivals"]
    begin=[begun[j]-at[j] for j in range(8,48)]
    assert verified<=started<=ten
    return dict(entered10=sorted(ten),started10=sorted(started),verified10=sorted(verified),
                emitted10=emitted,loans=loans,tail=retired,after_correction=corrected,fast=fast,
                begin=begin,late_start=sum(t>500 for t in begin),first_step=mean(begin),
                wait_for_gpu=mean(begun[j]-entered[j] for j in entered),
                first95=p95([r["times"][j][0]-at[j] for j in entered]),
                original95=p95([seq[-1] for seq in r["times"][:8]]))


def inspect(d,r):
    x=run(d,r,policy)
    timing=flow(d,r)
    assert timing["loans"]==x["evictions"]
    return {**x,**timing}


def audit(root,n):
    seed,offset=SCHEDULE[n]
    d=json.loads((root/f"traffic{n}.json").read_text())
    assert d["status"]=="ok" and d["repeats"]==2 and tuple(d["arms"])==ARMS[offset:]+ARMS[:offset]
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
    old=json.loads((root/"traffic82.json").read_text())
    for key in ("cfg","inputs","origins","ids","initial","pre_drop","work","base","reference",
                "arrivals","committed_only","stops","model","cohort","device","candidates","torch","triton"):
        if n==88 or key in ("model","cohort","device","torch","triton"):
            assert d[key]==old[key],key
    names={"lease_bench.py","lease_runtime.py","lease_policy.py","pool_memory.py","pool_policy.py",
           "booking.py","mapped_engine.py","admission_forecast.py","horizon.py"}
    for pattern in ("traffic*.py","rotation*.py","frontier*.py","document*.py"):
        names.update(p.name for p in Path(__file__).parent.glob(pattern))
    assert set(d["sources"])==names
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


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
