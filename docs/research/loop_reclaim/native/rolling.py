"""Necessary rolling delivery demand for whole-transfer replay with fixed lifetimes."""
from bisect import bisect_right
from pathlib import Path
from statistics import mean
import sys
import json

from audit_traffic import audit


def tightest(d,r):
    # A stream that is not yet done at s and is released by s+250
    # must have a delivery in (s,s+750] if its entire stream is on time.
    # Additions happen only at a_j-250. Ties at s are already delivered.
    arrivals=d["arrivals"]
    times=r["times"]
    starts={max(0,a-250) for a in arrivals}
    def active(s):
        return [i for i,(a,ts) in enumerate(zip(arrivals,times,strict=True))
                if a<=s+250 and ts[-1]>s]
    _,s=max((len(active(t)),-t) for t in starts)
    s=-s
    jobs=active(s)
    seen=[j for j in jobs if times[j][bisect_right(times[j],s)]<=s+750]
    return s,jobs,seen


def one(d,r):
    start,jobs,seen=tightest(d,r)
    # The check is a counterfactual with these lifetimes and a compact
    # single-owner pool. A split pool may have additional partial owners.
    slots=d["allocation"]["slots"]
    unit=d["cfg"]["length"]*21120
    need=max(0,(len(jobs)-slots)*132-96)*unit
    limit={}
    for bw in (48,56,64):
        max_complete=slots+int((bw*750*10**6+96*unit)//(132*unit))
        limit[str(bw)]=max(0,len(jobs)-max_complete)
    times=r["times"]
    late=set(j for j in jobs if j not in seen)
    for j in late:
        assert times[j][0]-d["arrivals"][j]>500 or any(
            b-a>750 for a,b in zip(times[j],times[j][1:]))
    return dict(start_ms=start,jobs=jobs,count=len(jobs),observed_distinct=len(seen),
                missed=sorted(late),whole_GB=round(need/1e9,6),
                whole_GB_s=round(need/750e6,5),min_missed_if_whole=limit)


def report(root,last):
    assert 25<=last<=28
    results={}
    for i in range(25,last+1):
        path=root/f"traffic{i}.json"
        d=json.loads(path.read_text())
        assert audit(path)==json.loads((root/f"traffic{i}_audit.json").read_text())
        cases={}
        for name in d["arms"]:
            vals=[one(d,r) for r in d["runs"] if r["arm"]==name]
            assert len(vals)==2
            cases[name]=dict(runs=vals,**{k:round(mean(v[k] for v in vals),4)
                for k in ("count","observed_distinct","whole_GB_s")})
        results[path.stem]=cases
    return results


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
