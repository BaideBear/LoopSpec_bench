"""Isolate publication timing on the measured schedule without rerunning it."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import sys

from band import BASE,PRIMARY
from continuation_report import metric
from band_report import report


def transitions(r):
    return [(i,j,op) for _,changes,_,_,_,_,_ in r["events"] for i,j,op in changes]


def trace(d,batch,rep):
    runs={r["arm"]:r for r in d["runs"] if r["rep"]==rep}
    x=runs[PRIMARY]
    y=runs["prefetch"]
    def restore(r):
        return {j:now for now,changes,_,_,_,_,_ in r["events"] for _,j,op in changes if op=="promote"}
    first=restore(x)
    paired=restore(y)
    totals=Counter(same_transitions=int(transitions(x)==transitions(y)),
                   same_selected=int(list(first)==list(paired)),replays=1)
    early=[]
    for j,at in enumerate(d["arrivals"]):
        ts=x["times"][j]
        scores={name:metric(r["times"][j],at) for name,r in runs.items()}
        measured=scores[PRIMARY]
        hold=first.get(j,ts[0])
        assert hold<=ts[1]
        # Only delay publication of a confirmed token, never accelerate it.
        delayed=metric([max(ts[0],hold),*ts[1:]],at)
        totals["actual"]+=measured["passed"]
        totals["hold"]+=delayed["passed"]
        totals["prefetch"]+=scores["prefetch"]["passed"]
        totals["order"]+=scores[BASE[0]]["passed"]
        totals["need"]+=scores[BASE[1]]["passed"]
        if hold<=ts[0]:
            assert measured==delayed
            continue
        totals["advanced"]+=1
        totals["earlier_needed"]+=measured["passed"] and not delayed["passed"]
        totals["later_better"]+=delayed["passed"] and not measured["passed"]
        totals["same_promotion"]+=int(j in paired)
        info=dict(batch=batch,rep=rep,j=j,query=d["ids"][j],
                  first=measured["first"],gap=measured["gap12"],second=measured["second"],
                  promotion=hold-at,prefetch=scores["prefetch"]["first"],order=scores[BASE[0]]["first"],
                  need=scores[BASE[1]]["first"],passed=measured["passed"],hold_passed=delayed["passed"])
        early.append(info)
    assert totals["advanced"]==x["stats"].get("early",0)
    assert totals["actual"]-totals["hold"]==totals["earlier_needed"]-totals["later_better"]
    return dict(batch=batch,rep=rep,counts=totals,early=early)


def run(root,last):
    summary=report(root,last)
    assert summary==json.loads((root/"band_report.json").read_text())
    trials=[]
    totals=Counter()
    for batch in range(47,last+1):
        d=json.loads((root/f"traffic{batch}.json").read_text())
        for rep in range(2):
            trial=trace(d,batch,rep)
            trials.append(trial)
            totals.update(trial["counts"])
    assert totals["actual"]==summary["pooled"][PRIMARY]["passed"]
    assert totals["prefetch"]==summary["pooled"]["prefetch"]["passed"]
    early=[v for trial in trials for v in trial["early"]]
    metrics={}
    if early:
        metrics["max_gap"]=max(v["gap"] for v in early)
        metrics["max_first"]=max(v["first"] for v in early)
        metrics["mean_gain_before_promotion"]=mean(v["promotion"]-v["first"] for v in early)
        metrics["mean_gain_vs_prefetch"]=mean(v["prefetch"]-v["first"] for v in early)
        metrics["unique_inputs"]=len({(v["batch"],v["j"]) for v in early})
    return dict(total=totals,metrics=metrics,trials=trials)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
