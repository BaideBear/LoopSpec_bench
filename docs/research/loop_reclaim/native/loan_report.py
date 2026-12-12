"""Disaggregate paused-session latency without grouping by observed scheduling decisions."""
import json
import sys
from itertools import product
from pathlib import Path
from statistics import mean

from audit_traffic import audit


def describe(path):
    d=json.loads(path.read_text())
    audit_data=audit(path)
    assert audit_data==json.loads(path.with_name(path.stem+"_audit.json").read_text())
    n=d["cfg"]["initial"]
    size=len(d["inputs"])
    resident=list(range(n))
    incoming=list(range(n,size))
    groups=dict(resident=resident,incoming=incoming,
                incoming_r24=[i for i in incoming if d["initial"][i][0]==3],
                incoming_other=[i for i in incoming if d["initial"][i][0]!=3],
                all=list(range(size)))
    assert len(groups["incoming_r24"])+len(groups["incoming_other"])==size-n
    rows={}
    for name in d["arms"]:
        runs=sorted((r for r in d["runs"] if r["arm"]==name),key=lambda r:r["rep"])
        assert [r["rep"] for r in runs]==list(range(d["repeats"]))
        trials=[]
        for r in runs:
            trials.append([dict(first=t[0]-a,second=t[1]-a,gap12=t[1]-t[0],
                                longest=max(y-x for x,y in zip(t,t[1:])),finish=t[-1]-a)
                           for t,a in zip(r["times"],d["arrivals"],strict=True)])
        rows[name]=(runs,trials)
    out={}
    for name,(runs,trials) in rows.items():
        result={}
        for group,ids in groups.items():
            if not ids:
                continue
            samples=[t[i] for t in trials for i in ids]
            avg={m:round(mean(r[m] for r in samples),3) for m in samples[0]}
            avg["count"]=len(ids)
            avg["late_first"]=sum(r["first"]>500 for r in samples)/len(trials)
            avg["late_gap"]=sum(r["longest"]>750 for r in samples)/len(trials)
            avg["late_gap12"]=sum(r["gap12"]>750 for r in samples)/len(trials)
            avg["passed"]=sum(r["first"]<=500 and r["longest"]<=750 for r in samples)/len(trials)
            result[group]=avg
        assert result["all"]["passed"]==audit_data["means"][name]["count_500_750"]
        out[name]=result
    comparisons={}
    for method,base in product(("series/head2","keep/head2","duo/head2"),
                               ("urgent/path","urgent/head2","fullseries/head2","series/head2",
                                "duoroot/head2","fullkeep/head2","drain/head2","q8/head2")):
        if method==base or method not in rows or base not in rows:
            continue
        def rate(name,f,g):
            return mean(1000*sum(x["first"]<=f and x["longest"]<=g for x in t)/r["ms"]
                        for r,t in zip(*rows[name],strict=True))
        win=tie=lose=0
        for f,g in product((400,450,500,550,600),range(500,1001,25)):
            difference=rate(method,f,g)-rate(base,f,g)
            if abs(difference)<1e-9:
                tie+=1
            elif difference>0:
                win+=1
            else:
                lose+=1
        # Paired differences average over repeats first, not over visitors.
        faster={}
        for k in ("first","second","longest","finish"):
            faster[k]=sum(mean(t[i][k] for t in rows[method][1])<mean(t[i][k] for t in rows[base][1])
                          for i in incoming)
        comparisons[method+" vs "+base]=dict(faster_incoming=faster,
                                               grid=dict(win=win,tie=tie,lose=lose))
    return dict(arms=out,comparisons=comparisons)


if __name__=="__main__":
    print(json.dumps({p.stem:describe(p) for p in map(Path,sys.argv[1:])},indent=2))
