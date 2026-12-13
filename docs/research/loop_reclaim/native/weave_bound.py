"""Optimistic deadline counts under an observed graph calendar. No replayed token contents."""
import json
from pathlib import Path
import sys


def offsets(path,length):
    # Index from the first graph where a row could be assigned.
    # The oldest root can finish after 4-depth graph executions.
    assert length>0 and path==sorted(set(path),reverse=True) and len(path)<=4
    return [3-path[i] if i<len(path) else 4+i-len(path) for i in range(length)]


def evaluate(d,r):
    events=r["events"]
    stops=[row[5] for row in events]
    entries={}
    first={}
    for t,(now,incoming,done,loads,rows,end,marked) in enumerate(events):
        for j in incoming:
            assert j not in entries
            entries[j]=t
        for j,lane,p,k in rows:
            if k:
                first.setdefault(j,t)
    details=[]
    for j in range(8,len(r["times"])):
        e=entries[j]
        start=first[j]
        actual=r["times"][j]
        p=d["initial"][j]
        assert e<start and stops[e]<=stops[start]
        steps=offsets(p,len(actual))
        due=[d["arrivals"][j]+500+100*i for i in range(len(actual))]
        best=[stops[e+1+t] for t in steps]
        after=[stops[start+t] for t in steps]
        assert all(a<=b<=c for a,b,c in zip(best,after,actual,strict=True))
        achieved,ready,admit=[all(t<=deadline for t,deadline in zip(ts,due,strict=True))
                              for ts in (actual,after,best)]
        expired=events[e][0]>due[0]
        assert int(achieved)<=int(ready)<=int(admit)<=int(not expired)
        parts=[achieved,ready and not achieved,admit and not ready,not admit and not expired,expired]
        assert sum(parts)==1
        details.append(dict(j=j,depth=p[0],entry=e,first=start,first_wait_ms=after[0]-best[0],
            category=parts.index(True),last_possible_margin=min(x-y for x,y in zip(due,best)),
            first_gap_ms=actual[0]-best[0]))
    return dict(batch=d["n"],mode=r["policy"],rate=r["rate"],rep=r["rep"],rows=details)


def collect(root,last):
    groups={}
    reports=[]
    for n in range(97,last+1):
        d=json.loads((root/f"weave{n}.json").read_text())
        for r in d["runs"]:
            z=evaluate(d,r)
            reports.append(z)
            key=("dev" if n==97 else "held")+str(r["rate"])
            arm=groups.setdefault(key,{}).setdefault(r["policy"],[0]*5)
            for entry in z["rows"]:
                arm[entry["category"]]+=1
    return dict(summary=groups,reports=reports)


def show(d):
    print("# 固定入场和实际图步时间后的提前交付空间\n")
    for t,(tag,group) in enumerate(d["summary"].items()):
        if t:
            print()
        print("## "+tag+"\n")
        print("| 方法 | 新到实际达标 | 首次获行后仍可追回 | 还需提前首次获行 | 已入场仍来不及 | 入场前已过首项期限 | 固定入场理想达标 |")
        print("|---|"+"---:|"*6)
        for name,x in sorted(group.items()):
            print(f'| {name} | '+" | ".join(map(str,x))+f' | {sum(x[:3])}/{sum(x)} |')


if __name__=="__main__":
    d=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(d)
    else:
        print(json.dumps(d,separators=(",",":")))
