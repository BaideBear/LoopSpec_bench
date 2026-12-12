"""Post-hoc robustness envelope. Baselines may change with the evaluated threshold."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit
from continuation_report import metric


def compare(path):
    d=json.loads(path.read_text())
    checked=audit(path)
    assert checked==json.loads(path.with_name(path.stem+"_audit.json").read_text())
    cfg=d["cfg"]
    n,h=cfg["initial"],cfg["hot"]
    groups={"protected":range(h),"interruptible":range(h,n),
            "incoming":range(n,len(d["arrivals"]))}
    method="sany/path"
    others=[arm for arm in d["arms"] if arm!=method]
    assert "urgent/path" in others and "anyrenew/path" in others and method in d["arms"]
    trials={}
    summary={}
    for name in d["arms"]:
        runs=sorted((r for r in d["runs"] if r["arm"]==name),key=lambda r:r["rep"])
        assert [r["rep"] for r in runs]==list(range(d["repeats"]))
        values=[[metric(t,a) for t,a in zip(r["times"],d["arrivals"],strict=True)] for r in runs]
        trials[name]=list(zip([r["ms"] for r in runs],values,strict=True))
        summary[name]={}
        for group,idx in groups.items():
            points=[v[i] for v in values for i in idx]
            summary[name][group]=dict(count=len(idx),
                passed=sum(t["passed"] for t in points)/len(values),
                **{k:round(mean(t[k] for t in points),3) for k in
                   ("first","second","finish","mean_token","worst")})
    def rate(name,f,g):
        return mean(1000*sum(t["first"]<=f and t["worst"]<=g for t in pts)/ms
                    for ms,pts in trials[name])
    outcomes=Counter()
    wins=Counter()
    grid={}
    for f,g in product(range(400,601,50),range(500,1001,25)):
        candidate=rate(method,f,g)
        control=max(others,key=lambda name:rate(name,f,g))
        best=rate(control,f,g)
        if (f,g)==(500,750):
            assert abs(candidate-checked["means"][method]["good_500_750"])<=.0000051
            assert best==max(rate(k,f,g) for k in others)
        label="tie" if abs(candidate-best)<1e-9 else ("win" if candidate>best else "loss")
        outcomes[label]+=1
        wins[control]+=1
        grid[f"{f}_{g}"]=dict(method=round(candidate,5),best=control,rate=round(best,5))
    return dict(groups=summary,best_other_frequency=wins,outcomes=outcomes,
                primary=grid["500_750"],grid=grid)


if __name__=="__main__":
    print(json.dumps({p.stem:compare(p) for p in map(Path,sys.argv[1:])},indent=2))
