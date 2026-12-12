"""Account for the origin of the longest token gaps in measured traces.

No timing simulator. A shortened stream of timestamps is a diagnostic only.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

from audit_stream import audit


def diagnose(run,limits):
    stops={tick[0]:i for i,tick in enumerate(run["ticks"])}
    assert len(stops)==len(run["ticks"]) and not any(t[7] for t in run["ticks"])
    hist=Counter()
    waits=Counter()
    first=[]
    rest=[]
    durations=Counter()
    for ts,limit in zip(run["times"],limits,strict=True):
        assert len(ts)==limit and limit>=3
        steps=[stops[b]-stops[a] for a,b in zip(ts,ts[1:])]
        spans=[b-a for a,b in zip(ts,ts[1:])]
        assert steps[0]==4 and all(1<=q<=4 for q in steps)
        hist.update(steps[1:])
        for j,duration in enumerate(spans):
            if duration>100:
                waits["first" if j==0 else "later"]+=1
        for a,b,q in zip(ts[1:-1],ts[2:],steps[1:]):
            durations[q]+=b-a
        first.append(spans[0])
        rest.append(max(spans[1:]))
    n=len(first)
    assert hist[4]==run["stats"].get("miss",0)
    assert sum(hist.values())+2*n==sum(limits)
    assert sum(hist[i] for i in (1,2,3))==run["stats"]["accepted"]
    assert sum((4-k)*v for k,v in hist.items())+run["stats"]["waste"]==sum(t[4] for t in run["ticks"])-sum(k*v for k,v in hist.items())-4*n
    checks=sum(max(a,b)<=100 for a,b in zip(first,rest))
    return dict(later_steps={i:hist[i] for i in range(1,5)},first_gap_mean_ms=round(mean(first),3),
                later_mean_ms_by_steps={k:round(durations[k]/hist[k],3) for k in durations},
                longest_is_first=sum(x>=y for x,y in zip(first,rest)),
                first_over_100ms=waits["first"],later_over_100ms=waits["later"],
                requests_with_all_gaps_le100=checks,
                requests_with_all_later_gaps_le100=sum(x<=100 for x in rest),
                waste=run["stats"]["waste"],decode_row_quanta=sum(t[4] for t in run["ticks"]))


def analyze(folder):
    # stream02/03 reuse the beginning of stream01. Count each prompt once.
    cases=[("stream01","wave"),("stream04","shortest"),("stream05","shortest")]
    ids=set()
    digests=set()
    total=Counter()
    details={}
    for tag,policy in cases:
        path=folder/(tag+".json")
        audit(path)
        d=json.loads(path.read_text())
        assert not ids.intersection(d["ids"]) and not digests.intersection(d["inputs"])
        ids.update(d["ids"])
        digests.update(d["inputs"])
        rows=[r for r in d["runs"] if r["policy"]==policy]
        metrics=[dict(pattern=r["pattern"],rep=r["rep"],**diagnose(r,d["limits"])) for r in rows]
        assert all(m["later_steps"]==metrics[0]["later_steps"] for m in metrics)
        details[tag]=dict(method=policy,requests=d["requests"],runs=metrics)
        total.update(metrics[0]["later_steps"])
    return dict(unique_requests=len(ids),later_steps=dict(total),details=details)


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
