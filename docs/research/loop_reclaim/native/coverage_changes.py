"""Account for both sides of changes in deadline coverage, with no model reruns."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

from audit_traffic import audit
from continuation_report import metric
from inspect_reservation import replay
from horizon_report import PRIMARY as PLEDGE, ARMS as LONG
from reserve_report import PRIMARY as RESERVE, ARMS as SHORT


def classify(d,primary,control):
    arrivals=d["arrivals"]
    count=len(arrivals)
    n=d["cfg"]["initial"]
    guests=set(replay(d,primary))
    other=set(replay(d,control))
    assert primary["rep"]==control["rep"]
    roots={j for j in range(n,count) if d["initial"][j][0]==3}
    assert guests<=roots and other<=roots
    totals=Counter({k:0 for k in (
        "gains","losses","primary","control","new_r24","missed_r24",
        "guest_gain","guest_loss","both_guest","guest_passed","guests",
        "other_gain","other_loss","old_gain","old_loss","new_past_1250",
        "control_past_1250","clear_gain","clear_loss","gap_violations",
        "missed_eligible_not_borrowed","missed_eligible_borrowed","retained")})
    ids=defaultdict(list)
    def margin(x):
        return min(500-x["first"],750-x["worst"])
    for j,at in enumerate(arrivals):
        p,c=(metric(r["times"][j],at) for r in (primary,control))
        a,b=p["passed"],c["passed"]
        totals["primary"]+=a
        totals["control"]+=b
        totals["retained"]+=a*b
        totals["gap_violations"]+=int(p["worst"]>750)
        if j>=n:
            totals["new_past_1250"]+=int(p["first"]>1250)
            totals["control_past_1250"]+=int(c["first"]>1250)
        if j in roots:
            totals["new_r24"]+=1
            if not b:
                totals["missed_r24"]+=1
                totals["missed_eligible_borrowed" if j in guests else "missed_eligible_not_borrowed"]+=1
        if j in guests:
            totals["guests"]+=1
            totals["guest_passed"]+=a
            totals["both_guest"]+=int(j in other)
        if a==b:
            continue
        label="gain" if a else "loss"
        kind="old" if j<n else ("guest" if j in guests else "other")
        key=kind+"_"+label
        totals["gains" if a else "losses"]+=1
        totals[key]+=1
        if min(abs(margin(p)),abs(margin(c)))>25:
            totals["clear_"+label]+=1
        ids[key].append([j,round(margin(p),3),round(margin(c),3)])
    assert totals["gains"]-totals["losses"]==totals["primary"]-totals["control"]
    assert totals["gains"]+totals["retained"]==totals["primary"]
    assert totals["guest_gain"]<=totals["missed_eligible_borrowed"]
    assert totals["missed_r24"]==totals["missed_eligible_borrowed"]+totals["missed_eligible_not_borrowed"]
    return dict(counts=dict(totals),changes=dict(ids))


def report(root,last):
    assert 29<=last<=38
    cases={}
    pools=defaultdict(lambda:defaultdict(Counter))
    for i in range(29,last+1):
        key=f"traffic{i}"
        path=root/(key+".json")
        a=audit(path)
        d=json.loads(path.read_text())
        assert a==json.loads((root/(key+"_audit.json")).read_text())
        name,options=(RESERVE,SHORT[:6]) if i<=32 else (PLEDGE,LONG)
        assert d["repeats"]==2
        rows={(r["arm"],r["rep"]):r for r in d["runs"]}
        assert len(rows)==len(d["runs"])
        cfg=d["cfg"]
        group=f'length_{cfg["length"]}' if i<=32 else f'ms_{cfg["horizon_ms"]}'
        details={}
        for other in options:
            if other==name:
                continue
            pairs=[]
            for rep in range(2):
                pair=classify(d,rows[name,rep],rows[other,rep])
                counts=pair["counts"]
                assert counts["primary"]==a["per_run"][name][rep]["count_500_750"]
                assert counts["control"]==a["per_run"][other][rep]["count_500_750"]
                pools[group][other].update(counts)
                pairs.append(pair)
            details[other]=pairs
        cases[key]=dict(primary=name,versus=details)
    return dict(cases=cases,pooled=pools)


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
