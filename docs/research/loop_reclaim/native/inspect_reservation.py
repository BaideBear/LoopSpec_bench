"""Reconstruct the decision-time budget for every single early delivery."""
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit,paths_by_session
from continuation_report import metric
from reserve_report import ARMS


def replay(d,r):
    cfg=d["cfg"]
    dt,copy=cfg["tick_ms"],cfg["copy_ms"]
    sent=r["times"]
    own=list(range(8))
    emitted=[0]*len(sent)
    paths=paths_by_session(8,8,r["events"])
    visits={}
    for now,changes,pending,_,_,rows,end in r["events"]:
        assert pending is None
        for i,b,*action in changes:
            if action==["visit"]:
                assert b not in visits and emitted[b]==0
                # Every other waiting guest must also have a route back.
                prior=[j for j in range(len(sent)) if j not in own and 0<emitted[j]<len(sent[j])]
                releases=[]
                for slot,j in enumerate(own):
                    remaining=d["work"][j]-emitted[j]
                    steps=remaining+3-paths[j][0][0]
                    releases.append(steps*dt+((2*dt+(2 if r["arm"].split("@")[0].endswith(("+wholecost","+needfull")) else 1)*copy) if slot==i else 0))
                releases.sort()
                obligations=[(sent[j][0]+750-now,dt*(4-paths[j][0][0])) for j in prior]
                obligations.append((750,4*dt))
                cursor=2*copy if r["arm"].split("@")[0].endswith(("+wholecost","+needfull")) else copy*72/132
                slack=[]
                for free,(due,compute) in zip(releases,sorted(obligations)):
                    cursor=max(cursor,free)+copy
                    slack.append(due-cursor-compute)
                ok=len(slack)==len(obligations) and min(slack)>=0
                if r["arm"].split("@")[0].endswith(("+reserve","+reservefifo","+fifo","+pledge","+wholecost","+need","+needfull","+solo","+needone")):
                    assert ok
                visits[b]=dict(pending=len(prior),allowed=ok,
                    minimum_slack=round(min(slack),4),admit=now)
            elif not action and b in visits:
                assert emitted[b]==1 and "root" not in visits[b]
                visits[b].update(root=paths[b][0][0],off=now-sent[b][0],after=sent[b][1]-now)
            own[i]=b
        for i,p,_ in rows:
            j=own[i]
            assert paths[j].popleft()==p
            while emitted[j]<len(sent[j]) and sent[j][emitted[j]]==end:
                emitted[j]+=1
    for b,v in visits.items():
        x=metric(sent[b],d["arrivals"][b])
        assert "root" in v and abs(v["off"]+v["after"]-x["gap12"])<1e-5
        v.update(first=x["first"],gap=x["gap12"],late_first=x["late_first"],
                 late12=x["late12"],passed=x["passed"])
    return visits


def summary(rows):
    selected=[v for r in rows for v in r.values()]
    def classify(xs):
        return dict(n=len(xs),passed=sum(v["passed"] for v in xs),
            first_miss=sum(v["late_first"] for v in xs),
            second_miss=sum(v["late12"] for v in xs),
            off=round(mean(v["off"] for v in xs),3) if xs else None,
            after=round(mean(v["after"] for v in xs),3) if xs else None)
    return dict(all=classify(selected),allowed=classify([v for v in selected if v["allowed"]]),
                rejected=classify([v for v in selected if not v["allowed"]]),traces=rows)


def report(root,last):
    assert 29<=last<=32
    cases={}
    for i in range(29,last+1):
        path=root/f"traffic{i}.json"
        d=json.loads(path.read_text())
        assert audit(path)==json.loads((root/f"traffic{i}_audit.json").read_text())
        assert d["arms"]==ARMS
        cases[path.stem]={name:summary([replay(d,r) for r in d["runs"] if r["arm"]==name])
                          for name in ARMS[1:9]}
    return cases


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
