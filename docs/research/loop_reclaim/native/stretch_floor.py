"""Exact minimum on a fixed graph trace under instantaneous first loads and reloads."""
import json
from pathlib import Path
import sys
from collections import Counter
from itertools import combinations


def measured(d,r):
    assert r["arm"]=="strict" and r["match"] and r["checked"]
    left=d["work"][:]
    held=[{(j,b) for j in range(8) for b in range(4)} for cap in range(4)]
    slots={i:(i//4,i%4) for i in range(32)}
    levels=Counter()
    points=[]
    drops=iter(r["drops"])
    drop=next(drops,None)
    for tick,(t,ent,done,moves,rows,end) in enumerate(r["events"],1):
        active={j for j,l,p,k in rows}
        paths={j:p for j,l,p,k in rows}
        reads={(j,b) for j,l,p,k in rows for b in p[:k]}
        while drop is not None and drop[0]==tick:
            _,j,b,slot,v,h=drop
            assert slots[slot]==(j,b) and [v,h,slot] in moves
            assert left[j]==len(paths[j]) and min(paths[j])>b
            levels[left[j]]+=1
            drop=next(drops,None)
        for j,b,slot in moves:
            slots[slot]=(j,b)
        for cap,old in enumerate(held):
            releasable={(j,b) for j,p in paths.items() if len(p)==left[j]<=cap
                        for b in range(min(p))}
            assert not releasable & reads
            held[cap]={(j,b) for j,b in old if j in active and (j,b) not in releasable}|reads
        assert held[3]<=held[2]<=held[1]<=held[0]
        assert held[3]<=set(slots.values()) and len(slots)<=36
        if reads:
            points.append(dict(tick=tick,counts=list(map(len,held)),rows=len(reads),
                               extra=sorted(held[1]-held[3]),paths=rows,
                               remaining={j:left[j] for j in sorted(active)}))
        for j,l,p,k in rows:
            left[j]-=int(k>0 and p[0]==3)
    assert not any(left) and drop is None and len(points)==len(r["preds"])
    return dict(horizon=r.get("horizon_ms",4000),rep=r["rep"],graphs=len(points),
                loans=[levels[b] for b in (1,2,3)],
                peak=[max(p["counts"][c] for p in points) for c in range(4)],
                overflow=[sum(p["counts"][c]>36 for p in points) for c in range(4)],
                witnesses=[max(points,key=lambda p:p["counts"][c]) for c in (1,2)])


def check():
    # All one-request states, all current residency masks, all prefix widths.
    # The greedy mask must be feasible and contained in every other legal mask.
    tests=0
    for m in range(1,5):
        for ids in combinations(range(4),m):
            p=ids[::-1]
            for left in (m,m+1):
                for k in range(m+1):
                    current=sum(1<<b for b in p[:k])
                    for cap in range(4):
                        dead=(1<<min(p))-1 if m==left<=cap else 0
                        for old in range(16):
                            greedy=old&~dead|current
                            possible=[new for new in range(16)
                                if (new&current)==current and not (old&~new&~dead)]
                            assert greedy in possible and all((greedy&a)==greedy for a in possible)
                            tests+=1
    return tests


def make(root,last):
    out={}
    for n in range(92,last+1):
        rows=[]
        for stem in ("traffic","stretch"):
            d=json.loads((root/f"{stem}{n}.json").read_text())
            for r in d["runs"]:
                if r["arm"]=="strict":
                    rows.append(measured(d,r))
        assert len(rows)==6
        out[n]=sorted(rows,key=lambda x:(x["horizon"],x["rep"]))
    return out


def table(data):
    print("| 批次 | 到达窗 ms | 正反序 | 图步 | 按剩余 1 / 2 / 3 项分组的实际覆盖 | 各规则峰值 | 超出 36 段的图步数 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    def join(x):
        return " / ".join(map(str,x))
    for n,rows in data.items():
        for r in rows:
            print(f'| {n} | {r["horizon"]} | {r["rep"]+1} | {r["graphs"]} | {join(r["loans"])} | '
                  f'{join(r["peak"])} | {join(r["overflow"])} |')
    print()
    for h in (3400,4000,4800):
        items=[r for g in data.values() for r in g if r["horizon"]==h]
        def total(k):
            return join([sum(v) for v in zip(*(r[k] for r in items),strict=True)])
        print(f'- {h} ms 共 {sum(x["graphs"] for x in items)} 图步，覆盖 {total("loans")} 次，'
              f'超限 {total("overflow")} 图步。')


if __name__=="__main__":
    if "--test" in sys.argv:
        print("Checked local dominance cases",check())
        sys.exit(0)
    data=make(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
