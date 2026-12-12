"""Regenerate the arrival audits and report matched, within-replay comparisons."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit
from traffic_grid import grid


def evaluate(paths):
    seen=set()
    totals=Counter()
    cases={}
    seeds={}
    for path in paths:
        d=json.loads(path.read_text())
        a=audit(path)
        assert a==json.loads(path.with_name(path.stem+"_audit.json").read_text())
        c=d["cfg"]
        key=(c["seed"],c["length"],c["warm"],c["initial"],c["hot"])
        same=[d[k] for k in ("ids","inputs","work","base","reference","initial","model","cohort")]
        assert seeds.setdefault(key,same)==same
        seen.update(d["inputs"])
        for k in ("runs","outputs","swaps"):
            totals[k]+=a[k]
        rows=a["per_run"]
        pairs={}
        for method,control in [
            ("urgent/head2","urgent/page"),("overlap/head2","boundary/head2"),
            ("lend/head2","whole/head2"),("lend/head2","urgent/head2"),
            ("lend/head2","urgent/path"),("series/head2","fullseries/head2"),
            ("series/head2","lend/head2"),("series/head2","urgent/path"),
            ("series/head2","urgent/head2"),("duo/head2","duoroot/head2"),
            ("duo/head2","series/head2"),("duoroot/head2","series/head2"),
            ("duo/head2","urgent/path"),("duo/head2","urgent/head2"),
            ("keep/head2","fullkeep/head2"),("keep/head2","series/head2"),
            ("keep/head2","urgent/path"),("keep/head2","urgent/head2")]:
            if method not in rows or control not in rows:
                continue
            assert all([r["rep"] for r in d["runs"] if r["arm"]==name]==list(range(d["repeats"]))
                       for name in (method,control))
            paired=list(zip(rows[method],rows[control],strict=True))
            values={}
            for k in ("ms","new_first","mean_finish","hot","worst_gap","max_pause",
                      "wire_GB","up","down","good_500_750","good_300_750","tokens_500_750"):
                assert all(y[k]>0 for _,y in paired) or k.startswith(("good","tokens","down"))
                if not all(y[k]>0 for _,y in paired):
                    continue
                sign=1 if k.startswith(("good","tokens")) else -1
                xs=[100*sign*(x[k]/y[k]-1) for x,y in paired]
                values[k]=dict(avg=round(mean(xs),4),rep=[round(v,4) for v in xs])
            for k in ("count_500_750","count_500_500","count_300_750"):
                values[k+"_delta"]=mean(x[k]-y[k] for x,y in paired)
            pairs[method+" vs "+control]=values
        guests={}
        for name in rows:
            first=[]
            second=[]
            for r in d["runs"]:
                if r["arm"]!=name:
                    continue
                for _,changes,*_ in r["events"]:
                    for i,b,*action in changes:
                        if action and action[0] in ("visit","next"):
                            t=r["times"][b]
                            first.append(t[0]-d["arrivals"][b])
                            second.append(t[1]-t[0])
            if first:
                guests[name]=dict(visits=len(first),first_ms=round(mean(first),3),
                                  second_gap_ms=round(mean(second),3),
                                  second_over_750=sum(x>750 for x in second))
        cases[path.stem]=dict(sha256=sha256(path.read_bytes()).hexdigest(),config=c,
                              guests=guests,improvement_pct=pairs)
    if len(paths)>=3:
        assert {str(k):v for k,v in grid(paths[:3]).items()}==json.loads(paths[0].with_name("traffic_grid.json").read_text())
    return dict(totals=totals,unique_histories=len(seen),cases=cases)


if __name__=="__main__":
    print(json.dumps(evaluate([Path(x) for x in sys.argv[1:]]),indent=2))
