"""Sensitivity at fixed measured schedules. Trigger thresholds are not retuned."""
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

from continuation_report import metric
from need_report import ARMS,PRIMARY,report


def envelope(rows):
    total=sum(ms for ms,_ in rows)
    xs=[x for _,batch in rows for x in batch]
    def counts(f,g):
        return sum(x["first"]<=f and x["worst"]<=g for x in xs)
    grid={(f,g):counts(f,g) for f,g in product(range(400,601,50),range(500,1001,25))}
    return grid,total,len(xs)


def summarize(arms):
    result={}
    ref,duration,n=envelope(arms[PRIMARY])
    for name,rows in arms.items():
        counts,ms,size=envelope(rows)
        assert size==n and counts.keys()==ref.keys()
        def compare(a,b):
            return "win" if a>b else "tie" if a==b else "loss"
        rate=Counter()
        coverage=Counter()
        limits={}
        for k,w in ref.items():
            f,g=k
            rate[compare(w*ms,counts[k]*duration)]+=1
            coverage[compare(w,counts[k])]+=1
            limits[f"{f}_{g}"]=dict(primary=w,other=counts[k],
                difference_per_s=round(1000*(w/duration-counts[k]/ms),7))
        assert sum(rate.values())==sum(coverage.values())==105
        result[name]=dict(n=n,rate=rate,coverage=coverage,limits=limits)
    return result


def build(root,last):
    data=report(root,last)
    assert data==json.loads((root/"need_report.json").read_text())
    pooled=defaultdict(lambda:defaultdict(list))
    cases={}
    for key,case in data["cases"].items():
        d=json.loads((root/(key+".json")).read_text())
        c=d["cfg"]
        group=f'ms_{c["horizon_ms"]}' if "horizon_ms" in c else f'length_{c["length"]}'
        arms=defaultdict(list)
        for r in d["runs"]:
            row=(r["ms"],[metric(t,at) for t,at in zip(r["times"],d["arrivals"],strict=True)])
            arms[r["arm"]].append(row)
            pooled[group][r["arm"]].append(row)
        outcomes=summarize(arms)
        for name in ARMS:
            assert outcomes[name]["limits"]["500_750"]["other"]==sum(case["arms"][name]["passed_counts"])
        cases[key]=outcomes
    return dict(primary=PRIMARY,cases=cases,pooled={k:summarize(rows) for k,rows in pooled.items()})


if __name__=="__main__":
    print(json.dumps(build(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
