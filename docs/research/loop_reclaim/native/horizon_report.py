"""Matched first/second delivery, user-tail costs, and rate over a longer queue."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit,p95
from continuation_report import metric
from inspect_reservation import replay
PRIMARY="sany+pledge@3/path"

ARMS="drain/path sany+pledge@3/path sany+order@3/path sany+immediate@3/path sanyfull+pledge@3/path sany+reserve@3/path sanyfull+wholecost@3/path".split()
SCHEDULE=[[121,5000],[122,5000],[121,6400],[122,6400],[121,4000],[122,4000]]
GROUPS={"old":range(2,8),"new":range(8,48),"middle":range(16,40),"hot":range(2)}
SLOS=list(product((400,500,600),(600,750,900)))


def per_run(d,r,a):
    x=[metric(t,at) for t,at in zip(r["times"],d["arrivals"],strict=True)]
    loans=replay(d,r)
    assert len(loans)==a.get("first_loans",0) and a["preempt"]==2*len(loans)
    assert len(x)==48 and sum(v["passed"] for v in x)==a["count_500_750"]
    assert d["arrivals"][39]>d["arrivals"][15]
    summary=dict(ms=r["ms"],wire=a["wire_GB"],avg=a["mean_finish"],p95=a["p95_finish"],
        passed=a["count_500_750"],visits=len(loans),guest_ok=sum(v["passed"] for v in loans.values()),
        guest_late12=sum(v["late12"] for v in loans.values()),
        middle_span=d["arrivals"][39]-d["arrivals"][15],horizon=d["cfg"]["horizon_ms"])
    for name,ids in GROUPS.items():
        for k in ("passed","late_first","late12","first","second","finish","worst","mean_token"):
            op=sum if k in ("passed","late_first","late12") else mean
            summary[name+"_"+k]=op(x[j][k] for j in ids)
        summary[name+"_p95"]=p95([x[j]["finish"] for j in ids])
        summary[name+"_gap_fail"]=sum(x[j]["worst"]>750 for j in ids)
    for f,g in SLOS:
        summary[f"slo_{f}_{g}"]=sum(v["first"]<=f and v["worst"]<=g for v in x)
    return summary,x


def combine(rows):
    results={k:round(mean(r[k] for r in rows),5) for k in rows[0]}
    for key,denom in (("passed","ms"),("middle_passed","middle_span"),("new_passed","horizon")):
        results[key+"_counts"]=[r[key] for r in rows]
        results[key+"_per_s"]=round(1000*sum(r[key] for r in rows)/sum(r[denom] for r in rows),6)
    return results


def paired(rows):
    out={}
    for name,controls in rows.items():
        if name==PRIMARY:
            continue
        by_group={}
        for group,idx in GROUPS.items():
            data={}
            for k in ("first","second","finish","worst","mean_token"):
                delays=[mean(a[j][k]-b[j][k] for a,b in zip(rows[PRIMARY],controls,strict=True)) for j in idx]
                data[k]=dict(earlier=sum(t<0 for t in delays),delta=round(mean(delays),4),
                             max_delay=round(max(delays),4))
            by_group[group]=data
        out[name]=by_group
    return out


def build(root,last):
    assert 33<=last<=38
    manifest=json.loads((root/"horizons.json").read_text())
    cases={}
    total=Counter()
    groups=defaultdict(lambda:defaultdict(list))
    seeds={}
    sources=None
    for n in range(33,last+1):
        key=f"traffic{n}"
        path=root/(key+".json")
        d=json.loads(path.read_text())
        a=audit(path)
        assert a==json.loads((root/(key+"_audit.json")).read_text())
        seed,ms=SCHEDULE[n-33]
        spec=manifest[str(seed)]
        c=d["cfg"]
        assert c==dict(cap=8,initial=8,hot=2,seed=seed,pattern="fast",length=1024,
                       backed=True,tick_ms=40.,copy_ms=200/3,n=24,warm=12,
                       horizon_ms=ms,stagger=True,committed=10)
        assert d["allocation"]["slots"]==8 and d["allocation"]["banks"]==6
        assert d["allocation"]["rows"]==32
        for k in ("ids","origins","inputs","work","stops","committed_only"):
            assert spec[k]==d[k]
        assert spec["arrivals"][str(ms)]==d["arrivals"]
        state={k:d[k] for k in ("initial","base","reference","pre_drop","model","cohort")}
        assert seeds.setdefault(seed,state)==state
        if sources is None:
            sources=d["sources"]
        assert sources==d["sources"] and "horizon.py" in sources
        assert d["arms"]==ARMS and d["repeats"]==2
        assert [r["arm"] for r in d["runs"]]==ARMS+ARMS[::-1]
        recs=defaultdict(list)
        trials=defaultdict(list)
        for r in d["runs"]:
            arm=r["arm"]
            v,x=per_run(d,r,a["per_run"][arm][r["rep"]])
            recs[arm].append(v)
            trials[arm].append(x)
            groups[str(ms)][arm].append(v)
        counts={k:a[k] for k in ("runs","outputs","swaps")}
        total.update(counts)
        cases[key]=dict(**counts,sha256=sha256(path.read_bytes()).hexdigest(),seed=seed,
            horizon_ms=ms,arms={k:combine(v) for k,v in recs.items()},primary_vs=paired(trials))
    return dict(primary=PRIMARY,total=total,cases=cases,pooled={
        ms:{k:combine(v) for k,v in arms.items()} for ms,arms in groups.items()})


if __name__=="__main__":
    print(json.dumps(build(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
