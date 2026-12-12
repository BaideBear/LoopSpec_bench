"""Check input identity and decompose exact per-request outcome changes."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_band import audit
from band import BASE,ARMS,PRIMARY
from continuation_report import metric
from fairness_report import IDENTITY

MATCH={47:39,48:40}
PAIRS=[(PRIMARY,x) for x in ARMS if x!=PRIMARY]+[
    ("prefetch","reserve"),("reserve",BASE[0]),("trim","prefetch"),
    ("trim",BASE[0]),("spare_all","prefetch_all"),("trim_all","prefetch_all")]


def summarize(rows):
    total=sum(v["ms"] for v in rows)
    counts=[v["passed"] for v in rows]
    result=dict(counts=counts,passed=sum(counts),rate=1000*sum(counts)/total,
                staged=sum(len(v["staged"]) for v in rows),
                advanced=sum(len(v["advanced"]) for v in rows),
                deferred=sum(v["deferred"] for v in rows))
    for k in ("ms","ticks","avg","old_finish","hot_finish","new_first","new_second",
              "new_finish","new_p95","host_bytes","d2d_bytes"):
        result[k]=mean(v[k] for v in rows)
    for k in ("old_passed","hot_passed","new_passed","over1250","new_late_first","new_late12"):
        result[k]=sum(v[k] for v in rows)
    result["max_step"]=max(v["max_step"] for v in rows)
    return result


def compare(d,a,trial,control):
    counts=Counter()
    changes=[]
    rates={}
    for rep in range(2):
        x,y=[a["arms"][k][rep] for k in (trial,control)]
        runs={v["arm"]:v for v in d["runs"] if v["rep"]==rep}
        for j,t in enumerate(d["arrivals"]):
            p,q=[metric(runs[k]["times"][j],t) for k in (trial,control)]
            assert p["passed"]==x["times"][j] and q["passed"]==y["times"][j]
            if j in x["advanced"]:
                counts["advanced"]+=1
                counts["early_first_late"]+=p["late_first"]
                counts["early_next_late"]+=p["late12"]
                counts["early_pass"]+=p["passed"]
            if p["passed"]==q["passed"]:
                continue
            kind="won" if p["passed"] else "lost"
            who="resident" if j<8 else ("advanced" if j in x["advanced"] else "other")
            counts[kind]+=1
            counts[who+"_"+kind]+=1
            changes.append([rep,j,who,kind])
    for first in range(400,601,50):
        for pause in range(500,1001,25):
            values=[]
            for k in (trial,control):
                v=[row for row in d["runs"] if row["arm"]==k]
                n=sum(ts[0]-at<=first and max(b-a for a,b in zip(ts,ts[1:]))<=pause
                      for row in v for ts,at in zip(row["times"],d["arrivals"],strict=True))
                values.append(n)
            if (first,pause)==(500,750):
                assert values[0]-values[1]==counts["won"]-counts["lost"]
            rates[first,pause]=values
    return dict(counts=counts,changes=changes),rates


def report(root,last):
    assert last in MATCH
    cases={}
    pooled=defaultdict(list)
    changes=defaultdict(Counter)
    grid=defaultdict(Counter)
    total=Counter()
    sources=None
    for batch in range(min(MATCH),last+1):
        key=f"traffic{batch}"
        path=root/(key+".json")
        d=json.loads(path.read_text())
        ref=json.loads((root/f"traffic{MATCH[batch]}.json").read_text())
        for k in IDENTITY:
            assert d[k]==ref[k],k
        assert d["arms"]==list(ARMS) and d["repeats"]==2
        assert {"band.py","band_memory.py","admission_forecast.py"}<=set(d["sources"])
        if sources is None:
            sources=d["sources"]
        assert sources==d["sources"]
        a=audit(path)
        assert a==json.loads((root/(key+"_audit.json")).read_text())
        total.update(runs=a["runs"],outputs=a["outputs"],observations=a["runs"]*len(d["work"]))
        for k,v in a["arms"].items():
            pooled[k].extend(v)
        v=d["allocation"]
        extra=sum(v[k] for k in ("final_band","extra_tail","extra_routes","extra_indices"))
        out=dict(sha256=sha256(path.read_bytes()).hexdigest(),matched=MATCH[batch],
                 extra_bytes=extra,peak=d["peak"],change_live_bytes=v["live"]-ref["allocation"]["live"],
                 arms={k:summarize(rows) for k,rows in a["arms"].items()},pairs={})
        for m,k in PAIRS:
            name=m+" vs "+k
            pair,counts=compare(d,a,m,k)
            out["pairs"][name]=pair
            changes[name].update(pair["counts"])
            for point,(left,right) in counts.items():
                grid[name][point,0]+=left
                grid[name][point,1]+=right
        cases[key]=out
    summary={k:summarize(rows) for k,rows in pooled.items()}
    pairs={}
    for m,k in PAIRS:
        name=m+" vs "+k
        v=grid[name]
        t,u=[sum(r["ms"] for r in pooled[j]) for j in (m,k)]
        x,y=summary[m],summary[k]
        assert x["passed"]-y["passed"]==changes[name]["won"]-changes[name]["lost"]
        points={s for s,i in v}
        assert len(points)==105
        tests={}
        for label,tx,ty in (("passed",1,1),("rate",t,u)):
            tests[label]=Counter("wins" if v[s,0]*ty>v[s,1]*tx else
                                 "losses" if v[s,0]*ty<v[s,1]*tx else "ties" for s in points)
        delta={z:100*(x[z]/y[z]-1) for z in ("rate","ms","avg","old_finish","new_second","new_p95","host_bytes")}
        pairs[name]=dict(changes=changes[name],pct=delta,sensitivity=tests)
    return dict(primary=PRIMARY,total=total,pooled=summary,pairs=pairs,cases=cases)


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
