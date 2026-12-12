"""Paired comparison against the no-loan schedule, using matched workload identities."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit,p95
from continuation_report import metric
from coverage_changes import classify
from fairness_report import IDENTITY
from inspect_reservation import replay

ARMS="sany+order@3/path sany+need@3/path sany+pledge@3/path sany+solo@3/path sany+needone@3/path sanyfull+need@3/path sanyfull+needfull@3/path".split()
ORDER,PRIMARY=ARMS[:2]
CONTROL=[29,30,31,32,33,34,37,38]


def measure(d,r,a):
    new=len(d["work"])-8
    metrics=[metric(t,start) for t,start in zip(r["times"],d["arrivals"],strict=True)]
    loans=replay(d,r)
    assert new in (16,40) and (a.get("first_loans",0) if r["arm"]=="drain/path" else a["first_loans"])==len(loans)
    assert a["preempt"]==len(loans)*2
    assert a["count_500_750"]==sum(x["passed"] for x in metrics)
    stats=dict(ms=r["ms"],wire=a["wire_GB"],passed=a["count_500_750"],avg=a["mean_finish"],
               visits=len(loans),guest_pass=sum(v["passed"] for v in loans.values()),
               guest_late12=sum(v["late12"] for v in loans.values()))
    for name,group in (("hot",metrics[:2]),("old",metrics[2:8]),("new",metrics[8:])):
        stats[name+"_p95"]=p95([x["finish"] for x in group])
        for k in ("passed","first","second","finish","mean_token","worst","late_first","late12"):
            stats[name+"_"+k]=(sum if k in ("passed","late_first","late12") else mean)(x[k] for x in group)
    if new==40:
        stats.update(middle=sum(x["passed"] for x in metrics[16:40]),
                     window=d["arrivals"][39]-d["arrivals"][15])
    return stats


def combine(rows):
    v={k:round(mean(r[k] for r in rows),5) for k in rows[0]}
    for key,den in (("passed","ms"),("middle","window")):
        if key in v:
            v[key+"_counts"]=[r[key] for r in rows]
            v[key+"_per_s"]=round(1000*sum(v[key+"_counts"])/sum(r[den] for r in rows),6)
    return v


def analyze(d,a,arms,primary):
    runs={(r["arm"],r["rep"]):r for r in d["runs"]}
    assert len(runs)==len(d["runs"])
    rows={k:[measure(d,runs[k,i],a["per_run"][k][i]) for i in (0,1)] for k in arms}
    pairs={k:[classify(d,runs[primary,i],runs[k,i]) for i in (0,1)] for k in arms if k!=primary}
    for name,data in pairs.items():
        for i,q in enumerate(data):
            assert q["counts"]["primary"]==rows[primary][i]["passed"]
            assert q["counts"]["control"]==rows[name][i]["passed"]
    return rows,pairs


def report(root,last):
    assert 39<=last<39+len(CONTROL)
    total=Counter()
    groups=defaultdict(lambda:defaultdict(list))
    contrast=defaultdict(lambda:defaultdict(Counter))
    cases={}
    sources=None
    for n in range(39,last+1):
        prior=CONTROL[n-39]
        key=f"traffic{n}"
        path=root/(key+".json")
        d=json.loads(path.read_text())
        ref=json.loads((root/f"traffic{prior}.json").read_text())
        for k in IDENTITY:
            assert d[k]==ref[k],k
        assert d["allocation"]["slots"]==8 and d["allocation"]["rows"]==32
        assert d["arms"]==ARMS and d["repeats"]==2
        assert [r["arm"] for r in d["runs"]]==ARMS+ARMS[::-1]
        files=d["sources"].copy()
        if "horizon_ms" in d["cfg"]:
            assert files.pop("horizon.py")==ref["sources"]["horizon.py"]
        assert "admission_forecast.py" in files
        if sources is None:
            sources=files
        assert sources==files
        c=d["cfg"]
        group=f'ms_{c["horizon_ms"]}' if "horizon_ms" in c else f'length_{c["length"]}'
        a=audit(path)
        assert a==json.loads((root/(key+"_audit.json")).read_text())
        counts={k:a[k] for k in ("runs","outputs","swaps")}
        total.update(counts)
        stats,pairs=analyze(d,a,ARMS,PRIMARY)
        for name,rows in stats.items():
            groups[group][name].extend(rows)
        for name,rows in pairs.items():
            for pair in rows:
                contrast[group][name].update(pair["counts"])
        cases[key]=dict(**counts,sha256=sha256(path.read_bytes()).hexdigest(),matched=prior,
                       arms={k:combine(v) for k,v in stats.items()},paired=pairs)
    return dict(total=total,primary=PRIMARY,cases=cases,comparisons=contrast,
                pooled={g:{k:combine(v) for k,v in arms.items()} for g,arms in groups.items()})


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
