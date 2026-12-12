"""Predecision predictions audited on order, where no loan changes the outcome."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

from audit_traffic import audit
from admission_forecast import first_if_waiting

ORDER="sany+order@3/path"


def trials(d,r):
    assert r["arm"]==ORDER
    cfg=d["cfg"]
    a,w,t=d["arrivals"],d["work"],r["times"]
    tick,copy=cfg["tick_ms"],cfg["copy_ms"]
    initial=cfg["initial"]
    own=list(range(initial))
    consumed=[0]*len(w)
    last=[None]*len(w)
    seen=set()
    rows={}
    for now,changes,pending,_,masks,paths,end in r["events"]:
        assert pending is None
        for i,j in changes:
            assert not consumed[j] and a[j]<=now and consumed[own[i]]==w[own[i]]
            own[i]=j
        # Only a decision with every slot full and loaded can issue a loan.
        if not changes and all(mask==15 for mask in masks) and len(paths)==initial:
            depths={own[i]:p[0] for i,p,k in paths}
            assert all(consumed[j]<w[j] and j in depths for j in own)
            donors=[j for j in own if j>=cfg["hot"] and consumed[j]>=3 and
                    w[j]-consumed[j]>2 and now+4*tick+2*copy<=last[j]+750]
            q={j:(a[j],w[j],d["initial"][j][0]) for j in range(initial,len(w))
               if a[j]<=now and j not in own and not consumed[j]}
            if donors and q:
                eligible=[j for j,(at,_,depth) in q.items() if j not in seen and
                          depth==3 and now+copy*36/132+tick<=at+500]
                if eligible:
                    owners=[(w[j]-consumed[j],depths[j]) for j in own]
                    solo,priority=first_if_waiting(now,tick,copy,owners,q)
                    for j in eligible:
                        seen.add(j)
                        rows[j]=dict(now=now,age=now-a[j],size=len(q),
                                     aged=any(now-z[0]>=1250 for z in q.values()),
                                     solo=solo[j]-a[j],queue=priority[j]-a[j])
        # Advance only after recording predictions. Do not use the measured
        # release times, future arrivals or later root depths in the estimate.
        for i,p,k in paths:
            j=own[i]
            while consumed[j]<w[j] and t[j][consumed[j]]<=end:
                assert t[j][consumed[j]]==end
                consumed[j]+=1
                last[j]=end
    assert consumed==w
    for j,v in rows.items():
        v["actual"]=t[j][0]-a[j]
        assert v["queue"]>=v["solo"]-1e-6
    return rows


def summarize(rows,field):
    out=Counter(dict(tp=0,fp=0,tn=0,fn=0))
    for v in rows:
        positive=v[field]>500
        correct=positive==(v["actual"]>500)
        out[("t" if correct else "f")+("p" if positive else "n")]+=1
    assert sum(out.values())==len(rows)
    return dict(out,n=len(rows))


def build(root,n):
    assert 29<=n<=38
    by_input={}
    pooled=defaultdict(list)
    for i in range(29,n+1):
        key=f"traffic{i}"
        path=root/(key+".json")
        d=json.loads(path.read_text())
        assert audit(path)==json.loads((root/(key+"_audit.json")).read_text())
        cfg=d["cfg"]
        group=f'length_{cfg["length"]}' if i<=32 else f'ms_{cfg["horizon_ms"]}'
        reps=[trials(d,r) for r in d["runs"] if r["arm"]==ORDER]
        assert len(reps)==2
        by_input[key]=reps
        for rep in reps:
            pooled[group].extend(rep.values())
    def report(rows):
        return {method:summarize(rows,method) for method in ("solo","queue")}
    return dict(inputs=by_input,pooled={k:dict(all=report(v),no_aged=report([t for t in v if not t["aged"]]))
                                      for k,v in pooled.items()})


if __name__=="__main__":
    print(json.dumps(build(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
