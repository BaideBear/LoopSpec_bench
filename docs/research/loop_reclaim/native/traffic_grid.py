"""Pressure sensitivity: equal histories, same work and arrivals, varied slot budget."""
import json
from pathlib import Path
from statistics import mean
from itertools import product
import sys

from audit_traffic import audit


def grid(paths):
    identity=None
    data=[]
    for path in paths:
        d=json.loads(path.read_text())
        check=audit(path)
        assert check==json.loads(path.with_name(path.stem+"_audit.json").read_text())
        same=[d[k] for k in ("model","cohort","ids","inputs","arrivals","work",
                             "initial","base","reference","arms","repeats")]
        same.append({k:v for k,v in d["cfg"].items() if k!="cap"})
        if identity is None:
            identity=same
        assert identity==same
        data.append(d)
    assert len(set(x["cfg"]["cap"] for x in data))==len(paths)
    groups={}
    for d in sorted(data,key=lambda x:x["cfg"]["cap"]):
        report={}
        for name in d["arms"]:
            records=[r for r in d["runs"] if r["arm"]==name]
            stats=[]
            for r in records:
                first=[ts[0]-a for ts,a in zip(r["times"],d["arrivals"])]
                gaps=[max(y-x for x,y in zip(ts,ts[1:])) for ts in r["times"]]
                stats.append((first,gaps,r["ms"]))
            counts={}
            for f,g in product((400,450,500,550,600),range(500,1001,25)):
                compliant=[sum(x<=f and y<=g for x,y in zip(a,b)) for a,b,_ in stats]
                counts[f"{f}_{g}"]=dict(count=mean(compliant),
                    rate=round(mean(1000*c/s[2] for c,s in zip(compliant,stats)),5))
            report[name]=dict(grid=counts,fail_first=mean(sum(x>500 for x in a) for a,b,m in stats),
                              fail_gap=mean(sum(y>750 for y in b) for a,b,m in stats),
                              both=mean(sum(x>500 and y>750 for x,y in zip(a,b)) for a,b,m in stats),
                              borderline=mean(sum(750<y<=775 for y in b) for a,b,m in stats))
        groups[d["cfg"]["cap"]]=report
    return groups


if __name__=="__main__":
    print(json.dumps(grid([Path(p) for p in sys.argv[1:]]),indent=2))
