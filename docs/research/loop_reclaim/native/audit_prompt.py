"""Check output, input work, causal timing and first-to-second delays. Cluster CPU."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from math import ceil
import json
import sys


def p95(xs):
    return sorted(xs)[ceil(.95*len(xs))-1]


def audit(path):
    d = json.loads(path.read_text())
    assert d["status"] == "ok"
    n,k = len(d["samples"]),d["steps"]
    ref = d["reference"]
    assert n==len(ref) and all(len(t)==k for t in ref) and k>=4
    assert len(set(d["inputs"]))==n and all(d["suffix_lengths"])
    keys=set(product(range(d["repeats"]),d["patterns"],d["arms"]))
    groups=defaultdict(list)
    arrivals={}
    for r in d["runs"]:
        name, pattern = r["name"], r["pattern"]
        keys.remove((r["rep"],pattern,name))
        assert r["tokens"] == ref
        physical = r["physical"]
        prompt = sum(d["suffix_lengths"])
        assert r["prefill_traces"]["final_prompt"]==prompt
        assert physical["core"]==8*(prompt+n*(k-1))+r["waste"]
        assert physical["pre"]==prompt+n*(k-1)+r["rejected"]-r.get("not_started",0)
        assert r["hits"]+r["rejected"]==r["proposed"]
        dropped = r.get("discarded_finals",0)
        assert r["head_roles"]["commit"]==n*k+dropped
        if name.startswith("prior"):
            assert r["submitted_priors"]==n
            guesses=d["calibration"]["guesses"]
            assert len(guesses)==n
            if "disagreements" in r:
                assert r["hold_first"]==(name=="prior_extend")
                assert r["stop_at_first"]==(name=="prior_rescue")
                for event in r["disagreements"]:
                    assert event["depth"] in (16,24) and event["old"]!=event["new"]
                    assert event["applied"]!=r["hold_first"]
                    if event["original"]:
                        assert event["old"]==guesses[event["rid"]]
            if name in ("prior","prior_protected"):
                assert sum(t[0]==t[1] for t in r["emitted_ms"])+dropped==r["prefill_traces"]["starts_with_child"]
                if name=="prior":
                    assert dropped==sum(g!=v[0] for g,v in zip(guesses,ref,strict=True))
        else:
            assert not dropped and not r.get("submitted_priors",0)
        assert physical["head"]>=r["rows"]["head"]+prompt-n
        if r["threshold"]==32 and not name.startswith("prior"):
            assert r["prefill_traces"]["starts_with_child"]==0
            assert physical["head"]==r["rows"]["head"]+prompt-n
        if r.get("protect"):
            assert r["prefill_traces"]["reclaimed"] >= r.get("not_started",0)
        if r["threshold"]==8 and not r["limit"] and not r.get("protect"):
            assert r["prefill_traces"]["starts_with_child"]==n
        stamps = r["emitted_ms"]
        arr = r["arrivals_ms"]
        assert len(stamps)==n and arrivals.setdefault(pattern,arr)==arr
        for i,t in enumerate(stamps):
            assert len(t)==k and sorted(t)==t
            assert arr[i]-.0001<=r["admitted_ms"][i]<=t[0]<t[-1]<=r["ms"]
        def dt(j):
            return [t[j]-a for t,a in zip(stamps,arr,strict=True)]
        assert abs(mean(dt(0))-r["first"]["mean"])<.0002
        assert abs(mean(dt(-1))-r["completion"]["mean"])<.0002
        gap = [t[1]-t[0] for t in stamps]
        groups[(pattern,name)].append(dict(ms=r["ms"],ttft=mean(dt(0)),p95_ttft=p95(dt(0)),
            second=mean(dt(1)),gap=mean(gap),p95_gap=p95(gap),fourth=mean(dt(3)),
            completion=mean(dt(-1)), ticks=r["ticks"], wasted=r["waste"],
            calls_core=r["calls"]["core"], head_rows=physical["head"],
            calls_head=r["calls"]["head"],
            pressure=r["prefill_traces"].get("pressure_ticks",0),
            reclaim=r["prefill_traces"].get("reclaimed",0),
            denied=r["prefill_traces"].get("head_denied",0),
            skipped=r["prefill_traces"].get("skipped",0)))
    assert not keys
    table={}
    for (pattern,name),runs in sorted(groups.items()):
        table.setdefault(pattern,{})[name]={key:round(mean(r[key] for r in runs),3)
                                             for key in runs[0]}
    deltas={}
    for pattern,arms in table.items():
        base=arms["barrier"]
        deltas[pattern]={m:{key:round(100*(1-r[key]/base[key]),2)
                            for key in ("ms","ttft","gap","second","fourth","completion")}
                         for m,r in arms.items() if m!="barrier"}
    return dict(runs=len(d["runs"]), matched=n*k*len(d["runs"]), table=table, reduction_percent=deltas)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
