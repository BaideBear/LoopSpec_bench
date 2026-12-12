"""Audit opportunities for proactive donation of immutable history bands.

Keep each measured baseline trace fixed. No service-time extrapolation.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from audit_rotation import audit


def opportunities(d,row):
    n,m,q,c=d["n"],d["m"],d["quantum"],d["rounds"]
    assert row["opening"]=="paced" and row["snapshot"]=="chain" and c>=2
    # Reconstruct pre-step decisions from only observable quota and depth.
    stats=defaultdict(Counter)
    observed=set()
    last=0
    for at,turns,masks,paths,widths in row["trace"]:
        for i,t in enumerate(turns):
            if not 0<t<2*c or not widths[i]:
                continue
            p=paths[i]
            idx=i+(t%2)*n
            sent=sum(x<=last for x in row["times"][idx])
            goal=q*((t+1)//2)
            if not (sent+1==goal and p[0]==3 and masks[i]==15):
                continue
            # A full-depth head at the left edge always yields one item.
            assert sum(x<=at for x in row["times"][idx])>=goal
            assert len(p)==widths[i] and (i,t+1) not in observed
            observed.add((i,t+1))
            group="last" if t+1==2*c else "mid"
            s=stats[group]
            s["eligible"]+=1
            for k in (4,3,2,1):
                bands=set(range(4))-set(p[:k])
                s[f"free{k}"]+=len(bands)
                s[f"nonzero{k}"]+=int(bool(bands))
                s[f"deferred{k}"]+=max(0,len(p)-k)
        last=at
    actual={(i,t) for _,changes,_ in row["switches"] for i,t,*_ in changes if t>1}
    assert observed<=actual
    for i,t in actual:
        group="last" if t==2*c else "mid"
        stats[group]["all"]+=1
    return stats


def summarize(paths):
    totals={}; reports={}
    for path in paths:
        d=json.loads(path.read_text())
        assert audit(path)==json.loads(path.with_name(path.stem+"_audit.json").read_text())
        data={}
        for row in d["runs"]:
            arm=row["arm"]
            if arm not in ("chain/path/paced","chain/page/paced"):
                continue
            for label,cnt in opportunities(d,row).items():
                data.setdefault(arm,{}).setdefault(label,Counter()).update(cnt)
                totals.setdefault(arm,{}).setdefault(label,Counter()).update(cnt)
        assert len(data)==2
        reports[path.stem]=data
    return dict(totals=totals,cases=reports)


if __name__=="__main__":
    print(json.dumps(summarize([Path(p) for p in sys.argv[1:]]),indent=2))
