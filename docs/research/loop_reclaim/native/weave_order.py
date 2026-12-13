"""Optimistic headroom of reordering admission times, with and without the existing age rule."""
from pathlib import Path
import json
import sys
from spend_bound import solve,allowed,check
from weave_bound import offsets


def case(d,r,observed):
    at=d["arrivals"][8:]
    times=[]
    original=[]
    ticks=[]
    stops=[]
    for i,(now,joined,done,moves,rows,end,marked) in enumerate(r["events"]):
        stops.append(end)
        for j in joined:
            times.append(now)
            ticks.append(i)
            original.append(j-8)
    assert len(times)==len(at)==40 and allowed(original,times,at,True)
    due=[[a+500+100*k for k in range(len(r["times"][j+8]))] for j,a in enumerate(at)]
    # Only count jobs that can meet all deadlines on the existing graph
    # clock. Permit uncounted jobs to run arbitrarily long after drain.
    def score(p,w,t):
        for s,limit in zip(offsets(p,len(w)),w,strict=True):
            i=t+1+s
            if i>=len(stops) or stops[i]>limit:
                return 0
        return 1
    h=[[score(d["initial"][j+8],w,t) for j,w in enumerate(due)] for t in ticks]
    cold=[[score([0],w,t) for w in due] for t in ticks]
    assert all(x>=y for a,b in zip(h,cold,strict=True) for x,y in zip(a,b,strict=True))
    old=sum(h[k][j] for k,j in enumerate(original))
    protected=solve(times,at,h,True)
    flexible=solve(times,at,h,False)
    zero=solve(times,at,cold,True)
    achieved=sum(x["category"]==0 for x in observed["rows"])
    assert old==sum(x["category"]<3 for x in observed["rows"])
    assert achieved<=old<=protected["count"]<=flexible["count"]<=40
    assert zero["count"]<=protected["count"]
    return dict(n=d["n"],rep=r["rep"],mode=r["policy"],actual=achieved,ideal=old,
                aged=protected["count"],open=flexible["count"],zero=zero["count"],
                order=[j+8 for j in original],aged_order=protected["order"],free_order=flexible["order"],
                zero_order=zero["order"],times=times)


def collect(root,last):
    proof=json.loads((root/"weave_bound.json").read_text())
    rows=[]
    for n in range(98,last+1):
        d=json.loads((root/f"weave{n}.json").read_text())
        for r in d["runs"]:
            z,=[x for x in proof["reports"] if (x["batch"],x["mode"],x["rep"])==(n,r["policy"],r["rep"])]
            rows.append(case(d,r,z))
    summary={}
    for mode in sorted({x["mode"] for x in rows}):
        group=[x for x in rows if x["mode"]==mode]
        assert len(group)==2*(last-97)
        summary[mode]={k:sum(x[k] for x in group) for k in ("actual","ideal","aged","open","zero")}
    return dict(summary=summary,total=80*(last-97),rows=rows)


def show(d):
    print(f'每种方法使用 {d["total"]} 个新请求轮次，仅固定原图时钟推算。\n')
    print("| 方法 | 实际达标 | 原顺序理想 | 保护久等者最优 | 放开顺序最优 | 深度归零并保护久等者 | 受保护时调整顺序的余量 |")
    print("|---|"+"---:|"*6)
    for name,x in d["summary"].items():
        print(f'| {name} | {x["actual"]} | {x["ideal"]} | {x["aged"]} | {x["open"]} | '
              f'{x["zero"]} | {x["aged"]-x["ideal"]} |')


if __name__=="__main__":
    if "--test" in sys.argv:
        print("Verified small assignments",check())
    else:
        root,last=Path(sys.argv[1]),int(sys.argv[2])
        if "--table" in sys.argv:
            d=json.loads((root/"weave_order.json").read_text())
            assert d["total"]==80*(last-97)
            show(d)
        else:
            print(json.dumps(collect(root,last),separators=(",",":")))
