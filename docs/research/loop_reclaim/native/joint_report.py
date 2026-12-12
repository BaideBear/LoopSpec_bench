"""Use observed timing for matched admission vs. simultaneous service trials."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

from audit_band import audit
from band_report import compare,summarize
from continuation_report import metric
from fairness_report import IDENTITY
from relay import BASE,JOINT,TEST

PAIRS=[("joint",k) for k in (*BASE,"spare","protect","joint_fifo","joint_checked")]+[
       ("joint_checked","relay"),("joint_checked",BASE[1]),("joint_fifo","protect")]
MATCH={53:50,54:51}


def trace(d,r,v):
    counters=Counter()
    early=set(v["advanced"])
    if r["arm"]==BASE[1]:
        early.update(op[1] for _,changes,*_ in r["events"] for op in changes if op[-1]=="visit")
    details={}
    for j in sorted(early):
        m=metric(r["times"][j],d["arrivals"][j])
        counters.update(early=1,met=m["passed"],late12=m["late12"],late1=m["late_first"])
        details[j]=dict(first=m["first"],gap=m["gap12"],second=m["second"],passed=m["passed"])
    witnesses=[]
    if r["arm"] in JOINT+("protect","relay","spare"):
        current=None
        for t,changes,_,_,_,rows,end in r["events"]:
            returns=[]
            for i,b,op in changes:
                if op=="select":
                    current=b
                elif op=="promote":
                    assert current==b
                    current=None
                elif op=="resume":
                    returns.append(b)
            if returns and any(i==8 and k==1 for i,_,k in rows):
                assert current is not None and current in early
                assert r["times"][current][0]==end
                assert all(j in early and r["times"][j][0]<=t for j in returns)
                assert len(set(returns+[current]))==len(returns)+1
                counters["joint"]+=1
                counters["joint_met"]+=details[current]["passed"]
                counters["parallel_returns"]+=len(returns)
                counters["parallel_met"]+=sum(details[j]["passed"] for j in returns)
                witnesses.append(dict(now=t,end=end,root=current,returns=returns))
        assert counters["joint"]==r["stats"].get("joint",0)
    counters["rotated"]=len(v.get("rotated",[]))
    counters["only_committed"]=sum(v["times"][j] for j in d["committed_only"])
    return dict(counts=counters,early={str(j):v for j,v in details.items()},witnesses=witnesses)


def compare_requests(d,a,m,k):
    pair,grid=compare(d,a,m,k)
    by=Counter()
    for rep,j,who,kind in pair["changes"]:
        group="resident" if j<8 else ("committed" if j in d["committed_only"] else
              ("R24" if d["initial"][j][0]==3 else "shallower"))
        by[group+"_"+kind]+=1
    pair["by_initial"]=by
    return pair,grid


def report(root,last):
    assert last in MATCH
    groups=defaultdict(list)
    total=Counter()
    sources=None
    cases={}
    changes=defaultdict(Counter)
    state=defaultdict(Counter)
    grid=defaultdict(Counter)
    counts=defaultdict(Counter)
    for n in range(53,last+1):
        k=f"traffic{n}"
        path=root/(k+".json")
        d=json.loads(path.read_text())
        ref=json.loads((root/f"traffic{MATCH[n]}.json").read_text())
        for field in IDENTITY+("device","torch","triton"):
            assert d[field]==ref[field],field
        for field in ("prefix","private","rows","slots","extra_tail","final_band"):
            assert d["allocation"][field]==ref["allocation"][field]
        assert d["arms"]==list(TEST) and d["repeats"]==2
        if sources is None:
            sources=d["sources"]
        assert d["sources"]==sources
        assert set(sources)==set(ref["sources"])
        assert {key for key,v in sources.items() if v!=ref["sources"][key]}=={"relay.py"}
        a=audit(path)
        assert a==json.loads((root/(k+"_audit.json")).read_text())
        total.update(runs=a["runs"],outputs=a["outputs"])
        cases[k]=dict(sha256=sha256(path.read_bytes()).hexdigest(),matched=MATCH[n],
                      outputs=a["outputs"],arms={},changes={})
        for name,rows in a["arms"].items():
            groups[name].extend(rows)
            traces=[]
            for r in d["runs"]:
                if r["arm"]==name:
                    detail=trace(d,r,rows[r["rep"]])
                    counts[name].update(detail["counts"])
                    traces.append(detail)
            cases[k]["arms"][name]=dict(**summarize(rows),traces=traces)
        for m,base in PAIRS:
            label=m+" vs "+base
            pair,g=compare_requests(d,a,m,base)
            cases[k]["changes"][label]=pair
            changes[label].update(pair["counts"])
            state[label].update(pair["by_initial"])
            for point,(x,y) in g.items():
                grid[label][point,0]+=x
                grid[label][point,1]+=y
    pooled={name:dict(**summarize(rows),details=counts[name]) for name,rows in groups.items()}
    delta={}
    for m,base in PAIRS:
        label=m+" vs "+base
        x,y=pooled[m],pooled[base]
        c=changes[label]
        assert x["passed"]-y["passed"]==c["won"]-c["lost"]
        v=grid[label]
        points={p for p,_ in v}
        assert len(points)==105
        wtl=Counter("wins" if v[p,0]*y["ms"]>v[p,1]*x["ms"] else
                    "losses" if v[p,0]*y["ms"]<v[p,1]*x["ms"] else "ties" for p in points)
        pct={z:100*(x[z]/y[z]-1) for z in ("rate","ms","avg","old_finish","new_first",
                                            "new_second","new_p95","host_bytes")}
        delta[label]=dict(pct=pct,changes=c,by_initial=state[label],rate_grid=wtl)
    return dict(total=total,cases=cases,pooled=pooled,pairs=delta)


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
