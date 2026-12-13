"""Reconstruct physical ownership, R32 emissions and the two rescaled arrival clocks."""
from pathlib import Path
from hashlib import sha256
import json
import sys

from audit_pool import run
from audit_lease import flow
from audit_cover import gaps
from audit_spend import payments
from test_pool_log import cases,change
import cap_study as study


def timeline(d,r):
    h=r["horizon_ms"]
    assert h in study.HORIZONS
    assert r["arrivals"]==study.arrivals(d["cfg"]["seed"],48,8,h)
    assert r["arrivals"][-1]==h
    return dict(d,cfg=dict(d["cfg"],horizon_ms=h),arrivals=r["arrivals"])


def inspect(d,r):
    x=run(d,r,study)
    y=flow(d,r)
    cap=0 if r["arm"]=="phase9" else int(r["arm"][-1])
    z=payments(d,dict(r,arm="strict"))
    assert not z["live"] and x["reloads"]==y["after_correction"]
    assert z["maximum"]<=[0,0,2,3][cap]
    from collections import Counter
    counts=Counter()
    left=d["work"][:]
    drops=iter(r["drops"])
    drop=next(drops,None)
    for tick,(t,ent,done,moves,rows,end) in enumerate(r["events"],1):
        by_user={j:p for j,l,p,k in rows}
        while drop is not None and drop[0]==tick:
            _,j,b,slot,v,h=drop
            assert left[j]==len(by_user[j])<=cap and min(by_user[j])>b
            counts[left[j]]+=1
            drop=next(drops,None)
        for j,l,p,k in rows:
            left[j]-=int(k>0 and p[0]==3)
    assert not any(left) and drop is None and sum(counts.values())==y["loans"]
    z["levels"]=[counts[k] for k in (1,2,3)]
    assert z["live"]+y["tail"]==y["loans"]==x["evictions"]
    users=gaps(d,r)
    assert [u["j"] for u in users if not u["fail"]]==x["passed"]
    new=users[8:]
    assert [u["start"] for u in new]==y["begin"]
    if r["arm"]=="phase9":
        assert not y["entered10"] and not y["loans"] and not x["reloads"]
    return dict(**x,**y,**z,users=users,horizon_ms=r["horizon_ms"],
                aged=sum(t>=1250 for t in x["waits"]),worst_wait=max(x["waits"]),
                mid=sum(sum(u["wait"]) for u in new),
                first_fail=sum(u["fail"]==1 for u in new),
                later_fail=sum(u["fail"]>1 for u in new))


def audit(root,n):
    old=json.loads((root/f"traffic{n}.json").read_text())
    d=json.loads((root/f"caps{n}.json").read_text())
    assert d["status"]==old["status"]=="ok" and d["repeats"]==2
    assert d.keys()==set(old)-{"arrivals"}|{"clocks"}
    assert d["cfg"]=={k:v for k,v in old["cfg"].items() if k!="horizon_ms"}
    assert d["cfg"]["seed"]==study.base.BATCH[n][0]
    assert d["clocks"]==list(study.HORIZONS) and d["arms"]==study.order(n)
    for field in set(d)-{"cfg","allocation","peak","runs","arms","clocks","sources"}:
        assert d[field]==old[field],field
    assert set(d["allocation"])==set(old["allocation"])
    for k in set(d["allocation"])-{"live","reserved"}:
        assert d["allocation"][k]==old["allocation"][k],k
    assert d["peak"]>=d["allocation"]["live"]
    hashes=old["sources"].copy()
    del hashes["spend_study.py"]
    assert all(hashes[k]==v for k,v in study.sources().items() if k in hashes)
    assert d["sources"]==hashes|study.sources()
    for name,digest in d["sources"].items():
        assert sha256((study.HERE/name).read_bytes()).hexdigest()==digest,name
    assert [(r["rep"],str(r["horizon_ms"])+"/"+r["arm"]) for r in d["runs"]]==[
        (i,j) for i in (0,1) for j in d["arms"][::1-2*i]]
    samples=[inspect(timeline(d,r),r) for r in d["runs"]]
    return dict(runs=len(samples),outputs=sum(d["work"])*len(samples),samples=samples)


def mutations(root,n):
    d=json.loads((root/f"caps{n}.json").read_text())
    count=0
    for r in d["runs"]:
        run(timeline(d,r),r,study)
        for v,key,value in [*cases(r),(r,"horizon_ms",4800),(r["arrivals"],8,0)]:
            with change(v,key,value):
                try:
                    run(timeline(d,r),r,study)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["arm"],key,value))
    return count


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if "--edits" in sys.argv:
        print("Rejected edited records",mutations(root,n))
    else:
        print(json.dumps(audit(root,n),indent=2))
