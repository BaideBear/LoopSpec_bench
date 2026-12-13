"""Detect unusually slow host-observed steps without altering the raw timing."""
from pathlib import Path
from statistics import median
import json
import sys
from audit_band import audit
from issue_horizon_report import ARMS,MAIN


def inspect(d,r):
    steps=[(i,t,end) for i,(t,ops,_,_,_,rows,end) in enumerate(r["events"]) if rows]
    center=median(end-t for _,t,end in steps)
    alerts=[]
    for i,t,end in steps:
        if end-t<=2*center:
            continue
        tags={"already_completed":[],"streaming":[],"waiting_first":[],"new_during_step":[],"future":[]}
        for j,(arrival,ts) in enumerate(zip(d["arrivals"],r["times"],strict=True)):
            if arrival>end:
                status="future"
            elif arrival>t:
                status="new_during_step"
            elif ts[-1]<=t:
                status="already_completed"
            elif ts[0]<=t:
                status="streaming"
            else:
                status="waiting_first"
            tags[status].append(j)
        assert sum(map(len,tags.values()))==len(d["arrivals"])
        alerts.append(dict(event=i,begin=t,end=end,ms=end-t,**tags))
    return dict(median=center,max_step=max(b-a for _,a,b in steps),alerts=alerts)


def rate(rows,k):
    xs=[a[k] for a in rows]
    return dict(counts=[s["passed"] for s in xs],
                full=1000*sum(s["passed"] for s in xs)/sum(s["ms"] for s in xs),
                middle=1000*sum(s["middle"] for s in xs)/sum(s["span"] for s in xs),
                new_p95=sum(s["new_p95"] for s in xs)/len(xs),
                arrival_passed=sum(s["new_passed"] for s in xs),
                committed_passed=sum(s["committed"] for s in xs))


def report(root,last):
    assert last in (61,62)
    runs=[]
    for n in range(61,last+1):
        path=root/f"traffic{n}.json"
        d=json.loads(path.read_text())
        a=audit(path)
        assert a==json.loads((root/f"traffic{n}_audit.json").read_text())
        for rep in range(2):
            checked={}
            for r in d["runs"]:
                if r["rep"]!=rep:
                    continue
                k=r["arm"]
                v=a["arms"][k][rep]
                s=inspect(d,r)
                assert s["max_step"]==v["max_step"]
                checked[k]=dict(**s,committed=sum(v["times"][i] for i in d["committed_only"]),
                                **{z:v[z] for z in ("ms","span","passed","new_p95","middle","new_passed")})
            assert set(checked)==set(ARMS)
            runs.append(dict(batch=n,rep=rep,**checked))
    by={}
    for k in ARMS[:-1]:
        by[k]={}
        for name,factor in (("all",None),("x2",2),("x3",3)):
            rows=[v for v in runs if factor is None or all(v[z]["max_step"]<=factor*v[z]["median"] for z in (MAIN,k))]
            stats=dict(rounds=[(v["batch"],v["rep"]) for v in rows])
            if rows:
                x,y=rate(rows,MAIN),rate(rows,k)
                stats.update(trial=x,control=y,delta={z:100*(x[z]/y[z]-1) if y[z] else None
                                                    for z in ("full","middle","new_p95")})
            by[k][name]=stats
    return dict(rounds=runs,pairs=by)


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
