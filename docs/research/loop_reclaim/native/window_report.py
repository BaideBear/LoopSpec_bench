"""First admission and later delivery tradeoffs. Run on n33 from the data folder."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit,paths_by_session
from continuation_report import metric
from fairness_report import IDENTITY
from first_window import bound

ARMS="slack@2/path sany+win@3/path sany+all@3/path sany+gate@3/path sany+front@3/path slack@3/path sany+cap@3/path sany@3/path sanyfull+win@3/path urgent@3/path drain/path".split()
PRIMARY="sany+win@3/path"
BASE="slack@2/path"


def resumed(d,r,xs):
    # For each actual first loan find next admission of the same guest.
    # Its next depth is the one recorded by the engine, including resets.
    own=list(range(8))
    paths=paths_by_session(8,8,r["events"])
    loans={}
    for now,changes,pending,_,_,rows,_ in r["events"]:
        assert pending is None
        for i,b,*action in changes:
            if action in (["visit"],["next"]) and r["times"][b][0]>now:
                assert b>=8 and b not in loans and paths[b][0][0]==3
                loans[b]=dict(admit=now)
            elif b in loans and "reentry" not in loans[b]:
                ts=r["times"][b]
                assert ts[0]<=now<ts[1]
                loans[b].update(reentry=now,root=paths[b][0][0],
                    off=now-ts[0],after=ts[1]-now,late12=xs[b]["late12"],
                    passed=xs[b]["passed"])
            own[i]=b
        for i,p,_ in rows:
            assert paths[own[i]].popleft()==p
    assert all("reentry" in v for v in loans.values())
    return loans


def samples(d,a):
    result=defaultdict(list)
    for r in d["runs"]:
        name=r["arm"]
        v=a["per_run"][name][r["rep"]]
        xs=[metric(t,start) for t,start in zip(r["times"],d["arrivals"],strict=True)]
        loans=resumed(d,r,xs)
        assert v.get("first_loans",0)==len(loans)
        passed=sum(x["passed"] for x in xs)
        assert passed==v["count_500_750"]
        row=dict(passed=passed,ms=r["ms"],avg=v["mean_finish"],wire=v["wire_GB"],
                 transfers=v["preempt"],worst=v["worst_gap"],p95=v["p95_finish"],
                 opportunities=v.get("first_opportunities",0),first_visits=len(loans),
                 later_visits=v.get("visits",0)+v.get("extra",0)-len(loans))
        for group,idx in (("hot",range(2)),("old",range(2,8)),("new",range(8,24))):
            for k in ("passed","first","second","third","gap12","late_first","late12",
                      "worst","finish","mean_token"):
                op=sum if k in ("passed","late_first","late12") else mean
                row[group+"_"+k]=op(xs[j][k] for j in idx)
            row[group+"_late_after_second"]=sum(xs[j]["late23"] or xs[j]["late_rest"] for j in idx)
        result[name].append((row,loans,xs))
    return result


def combined(rows):
    counts=[v["passed"] for v,_,_ in rows]
    output={k:round(mean(row[k] for row,_,_ in rows),5) for k in rows[0][0]}
    output.update(counts=counts,rate=round(sum(counts)*1000/sum(r["ms"] for r,_,_ in rows),5))
    later=[r for _,loans,_ in rows for r in loans.values()]
    output["first_loan_followup"]=dict(n=len(later),
        roots=[sum(x["root"]==i for x in later) for i in range(4)],
        late12=sum(v["late12"] for v in later),passed=sum(v["passed"] for v in later),
        **{k:round(mean(v[k] for v in later),4) if later else None for k in ("off","after")})
    return output


def contrasts(all_rows,primary=PRIMARY):
    def rate(records,f,g):
        return 1000*sum(x["first"]<=f and x["worst"]<=g for _,_,xs in records for x in xs)/sum(
            r["ms"] for r,_,_ in records)
    a=all_rows[primary]
    result={}
    for name,b in all_rows.items():
        if name==primary:
            continue
        comparisons={}
        for group,idx in (("old",range(2,8)),("new",range(8,24))):
            comparisons[group]={}
            for key in ("first","second","finish","mean_token","worst"):
                diffs=[mean(s[2][j][key]-t[2][j][key] for s,t in zip(a,b,strict=True)) for j in idx]
                comparisons[group][key]=dict(mean=round(mean(diffs),3),
                    earlier=sum(v<0 for v in diffs),max_delay=round(max(diffs),3))
        grid=Counter()
        for f,g in product(range(400,601,50),range(500,1001,25)):
            delta=rate(a,f,g)-rate(b,f,g)
            grid["win" if delta>0 else "loss" if delta<0 else "tie"]+=1
        result[name]=dict(by_id=comparisons,grid=grid)
    return result


def report(root,last):
    assert 25<=last<=28
    def read(k):
        return json.loads((root/(k+".json")).read_text())
    prior=set().union(*(read(f"traffic{i:02}")["inputs"] for i in range(1,25)))
    cases={}
    total=Counter()
    pooled=defaultdict(lambda:defaultdict(list))
    sources=None
    for i in range(25,last+1):
        key=f"traffic{i}"
        path=root/(key+".json")
        d=read(key)
        a=audit(path)
        assert a==read(key+"_audit")
        assert d["arms"]==ARMS and d["repeats"]==2
        assert [r["arm"] for r in d["runs"]]==ARMS+ARMS[::-1]
        c=d["cfg"]
        assert d["allocation"]["slots"]==c["cap"]==c["initial"]==8
        assert d["allocation"]["rows"]==32 and c["hot"]==2
        if sources is None:
            sources=d["sources"]
        assert d["sources"]==sources
        original=read(f"traffic{23+(i-25)%2}")
        if i<=26:
            for k in IDENTITY:
                assert original[k]==d[k],k
            group="overload"
        else:
            assert c==dict(original["cfg"],seed=i+92,length=1024,copy_ms=200/3)
            assert not set(d["inputs"])&prior
            prior.update(d["inputs"])
            group="validation"
        assert d["model"]==original["model"] and d["cohort"]==original["cohort"]
        rows=samples(d,a)
        for arm,v in rows.items():
            pooled[group][arm].extend(v)
        counts={k:a[k] for k in ("runs","outputs","swaps")}
        total.update(counts)
        cases[key]=dict(**counts,sha256=sha256(path.read_bytes()).hexdigest(),
            pressure=bound(d)["whole"],arms={k:combined(v) for k,v in rows.items()},
            primary_vs=contrasts(rows))
    return dict(total=total,cases=cases,primary=PRIMARY,baseline=BASE,
        pooled={label:{k:combined(v) for k,v in group.items()} for label,group in pooled.items()})


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
