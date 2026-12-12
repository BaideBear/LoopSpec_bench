"""Independent first-output attribution for 8-slot, 1536-token recovery tests."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit
from continuation_report import metric
from fairness_report import plan
from heldout_audit import paired


def first_loads(d,r):
    # First access to a nonresident session always comes from the host.
    # The current root can be confirmed once its tail and bands d..3
    # have arrived AND the remaining computation has run. These are
    # necessary milestones, not an estimate of the speed of another policy.
    c=d["cfg"]
    new=range(c["initial"],len(d["inputs"]))
    admitted={}
    for now,changes,pending,_,_,_,_ in r["events"]:
        assert pending is None
        for _,j,*action in changes:
            if j in new and j not in admitted:
                assert not action
                admitted[j]=now
    loaded=defaultdict(dict)
    for _,_,j,k,early,_,_,_,ready in r["transfers"]:
        assert not early
        if j in new:
            loaded[j].setdefault(k,ready)
    p=Counter()
    b=21120*c["length"]
    for j in new:
        assert set(loaded[j])=={-1,0,1,2,3}
        depth=d["initial"][j][0]
        release=d["arrivals"][j]
        admission=admitted[j]
        ready=max(loaded[j][k] for k in [-1,*range(depth,4)])
        first=r["times"][j][0]
        assert release<=admission<=ready+1 and ready<=first+1
        p["ready_after_arrival"]+=ready-release
        p["admit_after_arrival"]+=admission-release
        p["front_GB"]+=(4+32*(4-depth))*b/1e9
        p["full_GB"]+=132*b/1e9
        p["r24"]+=int(depth==3)
        if first-release>500:
            # Stage reached at the deadline. Do not attribute directly
            # to a particular cause; e.g. admission includes slot waits.
            key=("before_admission" if admission-release>500 else
                 "before_required_ready" if ready-release>500 else "after_required_ready")
            p[key]+=1
    for name in ("ready_after_arrival","admit_after_arrival"):
        p[name]/=len(new)
    return p


def one(d,r,v):
    m=[metric(t,a) for t,a in zip(r["times"],d["arrivals"],strict=True)]
    first=first_loads(d,r)
    late=sum(first[k] for k in ("before_admission","before_required_ready","after_required_ready"))
    assert late==sum(x["late_first"] for x in m[8:])
    assert v["count_500_750"]==sum(x["passed"] for x in m)
    return dict(passed=v["count_500_750"],wire_GB=v["wire_GB"],ms=r["ms"],
        avg=v["mean_finish"],old=mean(x["finish"] for x in m[2:8]),
        new=mean(x["finish"] for x in m[8:]),new_first=v["new_first"],
        new_second=mean(x["second"] for x in m[8:]),worst=v["worst_gap"],
        late_first=sum(x["late_first"] for x in m),late_gap=sum(x["worst"]>750 for x in m),
        late_both=sum(x["late_first"] and x["worst"]>750 for x in m),
        visits=v.get("visits",0)+v.get("extra",0),ticks=v["ticks"],
        **{k:first[k] for k in ("before_admission","before_required_ready","after_required_ready",
           "admit_after_arrival","ready_after_arrival","front_GB","full_GB","r24")})


def merge(rows):
    v={k:round(mean(r[k] for r in rows),5) for k in rows[0]}
    v["counts"]=[r["passed"] for r in rows]
    v["rate"]=round(1000*sum(v["counts"])/sum(r["ms"] for r in rows),5)
    return v


def report(root,last):
    assert last in (23,24)
    def read(name):
        return json.loads((root/(name+".json")).read_text())
    calibration=read("fairness_report")
    hashes=read("suffix_manifest")
    total=Counter()
    cases={}
    sources=None
    rows=defaultdict(list)
    for i in range(23,last+1):
        key=f"traffic{i}"
        path=root/(key+".json")
        a=audit(path)
        d=read(key)
        assert a==read(key+"_audit")
        original=read(f"traffic{i-2}")
        assert d["cfg"]==dict(original["cfg"],length=1536,copy_ms=100)
        assert hashes[key]["original"]==i-2 and hashes[key]["matched_suffix"]==768
        for k in ("ids","inputs","origins"):
            assert d[k]==hashes[key][k]
        for k in ("ids","work","arrivals","stops","committed_only","model","cohort","arms","repeats"):
            assert d[k]==original[k]
        if sources is None:
            sources=d["sources"]
        assert d["sources"]==sources==original["sources"]
        assert d["allocation"]["slots"]==8 and d["allocation"]["rows"]==32
        assert d["arms"]==plan(calibration["selected"]) and d["repeats"]==2
        assert [r["arm"] for r in d["runs"]]==d["arms"]+d["arms"][::-1]
        groups=defaultdict(list)
        for r in d["runs"]:
            name=r["arm"]
            v=one(d,r,a["per_run"][name][r["rep"]])
            groups[name].append(v)
            rows[name].append(v)
        counts={k:a[k] for k in ("runs","swaps","outputs")}
        total.update(counts)
        cases[key]=dict(**counts,sha256=sha256(path.read_bytes()).hexdigest(),
            peak_GB=round(d["peak"]/1e9,4),arms={k:merge(v) for k,v in groups.items()},
            pairs=paired(d,calibration))
    return dict(total=total,cases=cases,pooled={k:merge(v) for k,v in rows.items()})


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
