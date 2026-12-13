"""Locate which actual graph consumers waited behind full KV traffic on n33."""
from collections import Counter
from pathlib import Path
import json
import sys


def diagnose(root,numbers=(69,70)):
    records=[]
    counts={}
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        for r in d["runs"]:
            name=r["arm"]
            if not name.startswith(("predict","lead")):
                continue
            summary=counts.setdefault(name,Counter())
            ticks=[e for e in r["events"] if e[5]]
            pairs=r["consumed"]
            for one,two in zip(pairs[::2],pairs[1::2],strict=True):
                index,t,h,enter,first=one
                assert h==0 and two[:3]==[index,t,1]
                j,old,k,previous,parts,size=r["waves"][index]
                (release,start,finish),second=parts
                assert previous<t and first>=finish and two[4]>=second[2]
                now,ops,_,_,_,rows,end=ticks[t]
                assert [p[0] for i,p,k0 in rows if i==8 and k0]==[k]
                ahead=[[i,b,depth,ready] for i,old_owner,b,depth,early,down,up,s,ready in r["transfers"]
                       if depth>=0 and release<ready<=start]
                delay=first-enter+two[4]-two[3]
                summary.update(issued=1,ms=delay,long=int(delay>1),
                               behind_full=int(bool(ahead)),long_behind=int(delay>1 and bool(ahead)),
                               behind_ms=delay if ahead else 0.)
                records.append(dict(batch=n,rep=r["rep"],arm=name,who=j,step=t,old=old,band=k,
                    duration=end-now,decision=now,wait_ms=delay,ordinary_ahead=ahead,source_end=release,
                    dma_start=start,dma_end=finish,core_wait_start=enter,core_wait_end=first,
                    other_rows=sum(v for i,p,v in rows if i<8),operations=ops))
    return dict(summary=counts,records=sorted(records,key=lambda r:-r["wait_ms"]))


if __name__=="__main__":
    print(json.dumps(diagnose(Path(sys.argv[1])),indent=2))
