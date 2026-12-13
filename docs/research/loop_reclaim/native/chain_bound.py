"""Necessary admission deadlines with bounded displacement of every full-slot start."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import json
import random
import sys
from scipy.optimize import linear_sum_assignment


def upper(at,old,k,delay):
    # Any complete allocation is a permutation. First maximize the
    # number still possible, then minimize the number moved to a later
    # time. Preserve each unchosen request too, even when already late.
    n=len(old)
    assert n==len(at)==len(k)
    assert all(a<=t for a,t in zip(at,old))
    costs=[[(n+1)*int(t>a+500+100*z)+int(t>u) if a<=t and (delay is None or t<=u+delay)
            else float("inf") for t in old] for a,u,z in zip(at,old,k,strict=True)]
    rows,order=linear_sum_assignment(costs)
    assert list(rows)==list(range(n)) and sorted(order)==list(range(n))
    assigned=[old[i] for i in order]
    changes=[x-y for x,y in zip(assigned,old)]
    assert all(x>=a for x,a in zip(assigned,at))
    assert delay is None or max(changes)<=delay
    eligible=[i for i,(a,s,t) in enumerate(zip(at,k,assigned)) if t<=a+500+100*s]
    return dict(count=len(eligible),later=sum(x>0 for x in changes),max_ms=max(changes),
                admitted=assigned,eligible=eligible)


def check():
    rng=random.Random(91)
    for _ in range(64):
        at=[rng.randrange(5)*100 for _ in range(6)]
        old=[a+100*rng.randrange(3,12) for a in at]
        k=[rng.randrange(4) for _ in at]
        for delay in (0,100,250,None):
            u=upper(at,old,k,delay)
            def legal(v):
                return all(a<=x and (delay is None or x<=t+delay) for a,t,x in zip(at,old,v))
            def score(v):
                return (sum(x<=a+500+s*100 for x,a,s in zip(v,at,k)), -sum(x>t for t,x in zip(old,v)))
            assert (u["count"],-u["later"])==max(score(v) for v in permutations(old) if legal(v))


def study(root,ns):
    items=[]
    reports={}
    for n in ns:
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        for r in d["runs"]:
            k=r["arm"]
            v=a["arms"][k][r["rep"]]
            at=d["arrivals"][8:]
            entries={j:now for now,ops,*_ in r["events"] for i,j,_ in ops if i<8}
            assert len(entries)==40
            old=[entries[j] for j in range(8,48)]
            early=[]
            required=[]
            passed=set(v["passed"])-set(range(8))
            for j,t in entries.items():
                h=sum(t>d["arrivals"][j]+500+100*i for i in range(d["work"][j]))
                actual=sum(x<=t for x in r["times"][j])
                assert actual<=3 and (j not in passed or actual>=h)
                required.append((j,h))
            for j in range(8,48):
                c=len(d["base"][j])
                seq=d["candidates"][j][:3]
                exact=next((i for i in range(1,len(seq)) if seq[i]!=d["reference"][j][c+i-1]),len(seq))
                assert sum(x<=entries[j] for x in r["times"][j])<=exact
                early.append(exact)
            z=reports.setdefault(k,Counter())
            z.update(new=40,passed=len(passed),**{f"need{i}":sum(min(4,h)==i for _,h in required)
                                                 for i in range(5)})
            tests={}
            for name,budget in (("full",[0]*40),("one",[1]*40),("three",early)):
                prev=0
                for delay in (0,100,250,500,None):
                    label=name+"_"+str(delay)
                    trial=upper(at,old,budget,delay)
                    assert trial["count"]>=prev
                    prev=trial["count"]
                    if delay==0:
                        assert trial["admitted"]==old
                    tests[label]=trial
                    z[label]+=trial["count"]
                    z[label+"_later"]+=trial["later"]
            assert len(passed)<=tests["three_0"]["count"]
            items.append(dict(batch=n,arm=k,rep=r["rep"],at=at,old=old,early=early,
                              required=sorted(required),tests=tests))
    return dict(summary=reports,records=items)


def table(out):
    for key,title in (("dev","开发输入"),("new","留出输入")):
        if key not in out:
            continue
        if key=="new":
            print()
        print(f"## {title}，仅计新到会话")
        print()
        print("| 方案 | 实测达标 | 入场时已过期项数 0 / 1 / 2 / 3 / 至少 4 | 固定入场上界 无提前 / 一项 / 至多三项 | 三项且最多推迟 100 / 250 / 500 ms / 不限 | 250 ms 时至少推迟的会话数 |")
        print("|---|---:|---:|---:|---:|---:|")
        for k,x in out[key]["summary"].items():
            def values(keys):
                return " / ".join(str(x[z]) for z in keys)
            need=values(f"need{i}" for i in range(5))
            fixed=values(("full_0","one_0","three_0"))
            times=values("three_"+str(t) for t in (100,250,500,None))
            print(f'| {k} | {x["passed"]}/{x["new"]} | {need} | {fixed} | {times} | {x["three_250_later"]} |')


if __name__=="__main__":
    check()
    root,last=Path(sys.argv[1]),int(sys.argv[2])
    out=dict(dev=study(root,[75]))
    if last>=76:
        out["new"]=study(root,range(76,last+1))
    if "--table" in sys.argv:
        table(out)
    else:
        print(json.dumps(out,indent=2))
