"""Match workloads, check reuse of histories, report development and new seeds separately."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from audit_band import audit
from band_report import summarize,compare
from continuation_report import metric
from fairness_report import IDENTITY
from relay import BASE,STUDY as ARMS,PRIMARY

CASES={49:(117,"burst",47),50:(118,"fast",48),51:(123,"burst",None),52:(124,"fast",None)}
PAIRS=[(PRIMARY,k) for k in ARMS if k!=PRIMARY]+[
    ("rotate","one_normal"),("spare","one_normal"),("protect","rotate"),
    ("protect","spare"),("protect",BASE[1]),("relay_all","protect")]


def ingest(root,n):
    path=root/f"traffic{n}.json"
    d=json.loads(path.read_text())
    seed,pattern,match=CASES[n]
    c=d["cfg"]
    assert (c["seed"],c["pattern"],c["length"],c["warm"])==(seed,pattern,1536,12)
    assert c["backed"]==(pattern=="burst") and c["stagger"] and c["committed"]==4
    assert (c["n"],c["cap"],c["initial"],c["hot"],c["tick_ms"],c["copy_ms"])==(12,8,8,2,40,100)
    assert d["arms"]==list(ARMS) and d["repeats"]==2 and "horizon_ms" not in c
    if match:
        ref=json.loads((root/f"traffic{match}.json").read_text())
        for k in IDENTITY:
            assert d[k]==ref[k],k
        for k in ("slots","rows","prefix","private","final_band","extra_tail","logical"):
            assert d["allocation"][k]==ref["allocation"][k]
    assert {"relay.py","relay_memory.py","relay_bench.py","band_memory.py","band.py"}<=set(d["sources"])
    a=audit(path)
    assert a==json.loads((root/f"traffic{n}_audit.json").read_text())
    for r in d["runs"]:
        name=r["arm"]
        v=a["arms"][name][r["rep"]]
        loans=[op[1] for _,changes,*_ in r["events"] for op in changes if op[-1]=="visit"]
        assert len(loans)==len(set(loans)) and (not loans or name==BASE[1])
        early=set(v["advanced"]+loans)
        v["visits"]=len(early)
        v["rotations"]=len(v.get("rotated",[]))
        v["second_miss"]=sum(metric(r["times"][j],d["arrivals"][j])["late12"] for j in early)
        v["early_pass"]=sum(v["times"][j] for j in early)
        v["first_saved"]=sum(v["times"][j] and not a["arms"][BASE[0]][r["rep"]]["times"][j]
                             for j in early)
        v["resume_pass"]=sum(v["times"][j] for j in v.get("rotated",[]))
        v["committed_pass"]=sum(v["times"][j] for j in d["committed_only"])
        v["deep_pass"]=sum(v["times"][j] for j,p in enumerate(d["initial"]) if j>=8 and p[0]==3)
        v["deep"]=sum(p[0]==3 for p in d["initial"][8:])
        v["beyond_1250_second"]=sum(ts[1]-at>1250 for ts,at in zip(r["times"][8:],d["arrivals"][8:],strict=True))
        assert v["visits"]>=v["rotations"]>=0
    return d,a,sha256(path.read_bytes()).hexdigest()


def aggregate(rows):
    s=summarize(rows)
    for k in ("visits","rotations","second_miss","early_pass","first_saved","resume_pass","committed_pass",
              "deep_pass","deep","beyond_1250_second"):
        s[k]=sum(r[k] for r in rows)
    s["tail_down_bytes"]=sum(r.get("tail_down_bytes",0) for r in rows)/len(rows)
    return s


def build(group,batches):
    pool=defaultdict(list)
    change=defaultdict(Counter)
    outcomes=defaultdict(Counter)
    co=Counter()
    cases={}
    variants=defaultdict(list)
    for n in group:
        d,a,digest=batches[n]
        co.update(runs=a["runs"],outputs=a["outputs"],observations=len(d["runs"])*len(d["work"]))
        for name,rows in a["arms"].items():
            pool[name].extend(rows)
        out=dict(sha256=digest,matched=CASES[n][2],peak=d["peak"],
                 arms={k:aggregate(v) for k,v in a["arms"].items()},pairs={})
        for left,right in PAIRS:
            key=left+" vs "+right
            rec,grid=compare(d,a,left,right)
            out["pairs"][key]=rec
            change[key].update(rec["counts"])
            for point,(x,y) in grid.items():
                outcomes[key][point,0]+=x
                outcomes[key][point,1]+=y
            for rep in (0,1):
                u,v=(a["arms"][k][rep] for k in (left,right))
                variants[key].append(dict(batch=n,rep=rep,counts=u["passed"]-v["passed"],
                                rate_pct=100*((u["passed"]/u["ms"])/(v["passed"]/v["ms"])-1)))
        cases[f"traffic{n}"]=out
    arms={k:aggregate(v) for k,v in pool.items()}
    pairs={}
    for left,right in PAIRS:
        key=left+" vs "+right
        x,y=arms[left],arms[right]
        co1=change[key]
        assert x["passed"]-y["passed"]==co1["won"]-co1["lost"]
        pct={z:100*(x[z]/y[z]-1) for z in ("rate","ms","avg","old_finish","hot_finish",
                                           "new_first","new_second","new_p95","host_bytes")}
        by=outcomes[key]
        points={p for p,_ in by}
        assert len(points)==105
        sensitivity={}
        for metric_name,t,u in (("passed",1,1),("rate",x["ms"],y["ms"])):
            sensitivity[metric_name]=Counter("wins" if by[p,0]*u>by[p,1]*t else
                                            "losses" if by[p,0]*u<by[p,1]*t else "ties" for p in points)
        pairs[key]=dict(changes=co1,pct=pct,sensitivity=sensitivity,per_run=variants[key])
    return dict(totals=co,arms=arms,pairs=pairs,cases=cases)


def report(root,last):
    assert last in CASES
    seen=set()
    queries=set()
    for n in range(1,49):
        d=json.loads((root/f"traffic{n:02}.json").read_text())
        seen.update(d["inputs"])
        queries.update(d["ids"])
    assert len(seen)==384
    batches={}
    identity={}
    for n in range(49,last+1):
        d,a,digest=ingest(root,n)
        batches[n]=(d,a,digest)
        for field in ("model","cohort","torch","triton","device","sources"):
            assert d[field]==batches[49][0][field],field
        overlap=len(seen.intersection(d["inputs"]))
        identity[str(n)]=dict(history_overlap=overlap,query_overlap=len(queries.intersection(d["ids"])),
                         histories=len(d["inputs"]),queries=len(d["ids"]))
        if n<=50:
            assert overlap==24
        seen.update(d["inputs"])
        queries.update(d["ids"])
    result=dict(primary=PRIMARY,overlap=identity,known_histories=len(seen))
    for key,lo,hi in (("development",49,50),("new",51,52)):
        if lo<=last:
            result[key]=build(range(lo,min(last,hi)+1),batches)
    return result


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
