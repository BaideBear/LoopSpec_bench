"""Independently locate root stalls and reconstruct all six compact controls."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from audit_pool import run
from audit_lease import flow
from lease_bound import trace
from cover_study import policy,sources,order,BATCH,HERE
from test_pool_log import cases,change


def gaps(d,r):
    at=d["arrivals"]
    rows=[dict(j=j,wait=[0,0],ms=[0.,0.],start=None) for j in range(48)]
    for t,ent,done,moves,work,end in r["events"]:
        for j,slot,p,k in work:
            x=rows[j]
            if k:
                if x["start"] is None:
                    x["start"]=t-at[j]
                continue
            if x["start"] is None:
                continue
            # The scheduler always gives a row to each ready root. A
            # stalled user pays for the graph even if the copy ends earlier.
            i=int(r["times"][j][0]<=t)+int(r["times"][j][1]<=t)
            if i<2:
                x["wait"][i]+=1
                x["ms"][i]+=end-t
    for j,x in enumerate(rows):
        ts=[t-at[j] for t in r["times"][j]]
        x["first"],x["second"]=ts[:2]
        x["fail"]=next((i+1 for i,t in enumerate(ts) if t>500+i*100),0)
        x["margin"]=min(500+i*100-t for i,t in enumerate(ts))
        assert x["start"] is not None and 0<=x["start"]<=ts[0]<ts[1]
        assert x["ms"][0]<=ts[0]-x["start"]+1e-5 and x["ms"][1]<=ts[1]-ts[0]+1e-5
    return rows


def inspect(d,r):
    x=run(d,r,policy)
    y=flow(d,r)
    rows=gaps(d,r)
    assert [a["start"] for a in rows[8:]]==y["begin"]
    assert [a["j"] for a in rows if not a["fail"]]==x["passed"]
    if policy.LIMIT[r["arm"]]==9:
        assert not r["drops"] and not r["reloads"] and not y["entered10"]
    bound=trace(d,r) if policy.Cache(r["arm"]).loan else None
    return dict(**x,**y,gaps=rows,bound=bound)


def audit(root,n):
    prev=json.loads((root/f"traffic{n}.json").read_text())
    d=json.loads((root/f"cover{n}.json").read_text())
    assert d["status"]==prev["status"]=="ok" and d["repeats"]==2
    assert d["arms"]==order(n) and d["cfg"]["seed"]==BATCH[n][0]
    assert d.keys()==prev.keys()
    for key in set(d)-{"arms","runs","allocation","sources","peak"}:
        assert d[key]==prev[key],key
    assert set(prev["allocation"])==set(d["allocation"])
    for key in set(prev["allocation"])-{"live","reserved"}:
        assert d["allocation"][key]==prev["allocation"][key]
    assert d["peak"]>=d["allocation"]["live"]
    assert d["sources"]=={**prev["sources"],**sources()}
    for name,digest in d["sources"].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==digest
    assert [(r["rep"],r["arm"]) for r in d["runs"]]==[(i,k) for i in (0,1) for k in order(n)[::1-2*i]]
    samples=[inspect(d,r) for r in d["runs"]]
    return dict(runs=len(samples),outputs=sum(d["work"])*len(samples),samples=samples)


def mutations(root,n):
    d=json.loads((root/f"cover{n}.json").read_text())
    count=0
    for r in d["runs"]:
        run(d,r,policy)
        for v,key,replacement in cases(r):
            with change(v,key,replacement):
                try:
                    run(d,r,policy)
                except AssertionError:
                    count+=1
                else:
                    raise AssertionError((r["arm"],count,key,replacement))
    return count


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if "--edits" in sys.argv:
        print("Rejected edited records",mutations(root,n))
    else:
        print(json.dumps(audit(root,n),indent=2))
