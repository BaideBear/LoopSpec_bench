"""Which decisions actually require depth or a second-delivery forecast?

Replay just the decision at each logged state. Do not synthesize later clocks.
"""
import json
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

from audit_band import trace_paths
from relay import select,rank
from relay_report import report

NAMES=("rotate","protect","relay","relay_all")


def inspect(d,r):
    at,w,c=d["arrivals"],d["work"],d["cfg"]
    mode=r["arm"]
    paths=trace_paths(d,r)
    seen=[0 for j in w]
    owners=list(range(8))
    current=None
    events=[]
    selected=[]
    counts=Counter()
    for now,changes,_,_,masks,rows,end in r["events"]:
        queue=[j for j,t in enumerate(at) if t<=now and j not in owners and seen[j]<w[j]]
        owed={j for j in queue if seen[j]}
        assert all(seen[j]==1 for j in owed)
        idle=[i for i,j in enumerate(owners) if seen[j]==w[j]]
        state=[SimpleNamespace(sent=r["times"][j][:seen[j]],outputs=range(seen[j]),
                               limit=w[j],depths=lambda j=j:paths[j][0]) for j in range(len(w))]
        if (not idle and queue and masks==[15]*8 and
                (current is None or current in owed)):
            choice={m:select(c,state,at,now,owners,queue,m) for m in NAMES}
            assert choice[mode]==(changes[0][1] if changes else None)
            counts["decisions"]+=1
            counts["offers"]+=int(choice["protect"] is not None)
            counts["second_veto"]+=int(choice["protect"]!=choice["relay"])
            counts["first_change"]+=int(choice["relay"]!=choice["relay_all"])
        if changes and changes[0][2]!="select":
            expected=sorted(queue,key=lambda j:rank(j,state,at,now,c,mode))
            if current is not None and current not in owed:
                expected.remove(current)
                expected.insert(0,current)
            assert expected[:len(changes)]==[j for i,j,op in changes]
            for i,j,op in changes:
                if owed and j in owed:
                    depth=paths[j][0][0]
                    fifo=min(owed,key=lambda q:(r["times"][q][0],q))
                    counts["returns"]+=1
                    counts["contested"]+=int(len(owed)>1)
                    counts["fifo_different"]+=int(j!=fifo)
                    counts[f"return_R{depth*8}"]+=1
                    sent=r["times"][j]
                    assert sent[0]<=now<=sent[1]
                    events.append(dict(j=j,slots=len(owed),fifo=fifo,root=depth*8,
                                 admission=now,first=sent[0],second=sent[1],
                                 gap=sent[1]-sent[0],late=sent[1]-sent[0]>750))
                    owed.remove(j)
                elif owed:
                    counts["bypassed"]+=1
                owners[i]=j
                if current==j:
                    current=None
        elif changes:
            current=changes[0][1]
            selected.append(current)
        for i,p,k in rows:
            j=current if i==8 else owners[i]
            assert p==paths[j].popleft()
            while seen[j]<w[j] and r["times"][j][seen[j]]==end:
                seen[j]+=1
    assert seen==w and not any(paths.values())
    assert len(events)==r["stats"].get("early",0)
    return dict(rep=r["rep"],arm=mode,counts=counts,selected=selected,returns=events)


def build(root,last):
    ref=report(root,last)
    assert ref==json.loads((root/"relay_report.json").read_text())
    result={}
    for name in ("development","new"):
        if name not in ref:
            continue
        totals={m:Counter() for m in NAMES}
        detail={}
        for key in ref[name]["cases"]:
            d=json.loads((root/(key+".json")).read_text())
            rows=[inspect(d,r) for r in d["runs"] if r["arm"] in NAMES]
            for row in rows:
                totals[row["arm"]].update(row["counts"])
            detail[key]=rows
        result[name]=dict(totals=totals,cases=detail)
    return result


if __name__=="__main__":
    print(json.dumps(build(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
