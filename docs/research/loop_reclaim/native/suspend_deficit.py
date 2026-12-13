"""Classify deficits after actual early R32 confirmations on two arrival traces."""
from collections import Counter
from pathlib import Path
import json
import sys
from audit_band import trace_paths
from suspend_prefix import CLOCKS,pace,feasible


def analyze(root):
    records=[]
    for n in (61,62):
        d=json.loads((root/f"traffic{n}.json").read_text())
        audit=json.loads((root/f"traffic{n}_audit.json").read_text())
        for r in d["runs"]:
            if r["arm"]!="joint_fifo":
                continue
            early=audit["arms"][r["arm"]][r["rep"]]["advanced"]
            paths=trace_paths(d,r)
            assert sorted(k for _,k,act in r["decisions"] if act=="verify")==early
            for j in early:
                ts=r["times"][j]
                at=d["arrivals"][j]
                entered=[now for now,cs,*_ in r["events"] for i,b,act in cs if i<8 and b==j]
                assert len(entered)==1 and ts[0]<=entered[0]<ts[1]
                assert paths[j][0][0]==3
                bad=[i+1 for i,t in enumerate(ts) if t>at+500+100*i]
                # Smallest uniform advance of the remaining delivery times
                # that would suffice on this frozen trace. No timing is
                # assumed achievable by a different scheduler.
                need=max(0.,max(t-at-500-100*i for i,t in enumerate(ts) if i))
                records.append(dict(batch=n,rep=r["rep"],id=j,after=8*paths[j][1][0],
                    relative=[t-at for t in ts],full_ms=entered[0]-at,miss100=bad,advance_ms=need))
    assert len(records)==44
    grid={}
    for step in CLOCKS:
        counts=Counter()
        for x in records:
            ts=x["relative"]
            bad=[i+1 for i,t in enumerate(ts) if t>500+step*i]
            assert (not bad)==feasible(pace(ts,0),step)
            if not bad:
                counts["pass"]+=1
            elif bad[0]==1:
                counts["first"]+=1
            else:
                counts["later"]+=1
                counts["second_only"]+=int(bad==[2])
                counts["second_and_more"]+=int(bad[0]==2 and len(bad)>1)
                for k in (2,3,4):
                    counts[f"through_{k}"]+=int(bad[-1]<=k)
        grid[step]=counts
    return dict(grid=grid,after=Counter(x["after"] for x in records),records=records)


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
