"""Whole-history paired summaries, keeping both orderings of each input together."""
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean
import sys

from audit_sweep import audit


def compare(d,a,left,right):
    x=a["summary"]["all"][left]
    y=a["summary"]["all"][right]
    xs=a["pairs"]
    vals=[]
    for j,t in enumerate(d["trials"]):
        q=[z["items"] for z in xs if z["j"]==j]
        assert len(q)==2
        def avg(k,field):
            return mean(v[k][field] for v in q)
        vals.append([avg(left,"last"),avg(right,"last")])
    # This resamples inputs, not replications or tokens. It describes
    # variability across the 16 histories of this particular workload.
    g=random.Random(147)
    boot=[]
    for _ in range(5000):
        sample=g.choices(vals,k=len(vals))
        boot.append(100*(sum(u for u,v in sample)/sum(v for u,v in sample)-1))
    boot.sort()
    return dict(last_change_pct=100*(x["last"]/y["last"]-1),first_delta_ms=x["first"]-y["first"],
                upload_change_pct=100*(x["bytes"]/y["bytes"]-1),
                histories_faster=sum(u<v for u,v in vals),last_bootstrap_pct=[boot[124],boot[4874]])


def study(root):
    out={}
    seen=set()
    for n in (1,2):
        stem=f"sweep{n:02}"
        d=json.loads((root/(stem+".json")).read_text())
        a=audit(d)
        assert a==json.loads((root/(stem+"_audit.json")).read_text())
        assert seen.isdisjoint(d["inputs"])
        seen.update(d["inputs"])
        trials=d["trials"]
        counts=Counter(tuple(8*k for k in t["path"]) for t in trials)
        pairs=[("first","serial"),("sweep","serial"),("sweep","full_path"),("first","full_path")]
        if n==2:
            pairs.extend([("first_split","serial"),("sweep_split","serial"),
                          ("first_split","first"),("sweep_split","sweep")])
        blocks=Counter(tuple(t["runs"][0]["verified"]) for t in trials)
        out[stem]=dict(seed=d["seed"],distinct_blocks=len(blocks),most_common_count=max(blocks.values()),
                       distinct_references=len({tuple(t["reference"]) for t in trials}),
                       starts={str(k):v for k,v in counts.items()},
                       lengths=Counter(len(t["runs"][0]["verified"]) for t in trials),
                       rejected=sum(t["runs"][0]["stop"] for t in trials),
                       results={l+" vs "+r:compare(d,a,l,r) for l,r in pairs})
    return out


if __name__=="__main__":
    print(json.dumps(study(Path(sys.argv[1])),indent=2))
