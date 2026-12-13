"""Exact selection for a *relaxed*, fixed-clock early service problem.

Each output's deficit is available from arrival and due by its original
deadline. Ignore precedence, transfer time and all work after admission.
The answer bounds a particular mechanism. It is not an online speedup.
"""
from collections import Counter
from functools import lru_cache
from heapq import heappush,heappop
from pathlib import Path
import json
import random
import sys

MODES=("gap3","gap2",1,2,3,4,6,8,12,32)


def edf(tasks,supply,mask):
    # Unit jobs. Every row option in a graph has the same time window.
    items=sorted(t for j,seq in enumerate(tasks) if mask>>j&1 for t in seq)
    ptr=0
    heap=[]
    for start,end,cap in supply:
        while ptr<len(items) and items[ptr][0]<=start:
            a,d,w=items[ptr]
            heappush(heap,(d,w))
            ptr+=1
        while heap and cap:
            due,work=heappop(heap)
            if due<end:
                return False
            if work>cap:
                heappush(heap,(due,work-cap))
            cap-=min(cap,work)
    return ptr==len(items) and not heap


def select(tasks,supply):
    # After deleting zero-capacity steps every unit of work has a contiguous
    # interval of eligible graph rows. Hall inequalities on intervals suffice.
    # Any violated interval yields a set that cannot all be selected.
    from bisect import bisect_left,bisect_right
    supply=[s for s in supply if s[-1]>0]
    starts=[s[0] for s in supply]
    ends=[s[1] for s in supply]
    assert starts==sorted(starts) and ends==sorted(ends)
    prefix=[0]
    for _,_,k in supply:
        prefix.append(prefix[-1]+k)
    first={}
    last=set()
    loads=[]
    pool=0
    for j,row in enumerate(tasks):
        assert row and len(set(a for a,b,k in row))==1
        start=bisect_left(starts,row[0][0])
        first[j]=start
        weights=Counter()
        for _,due,w in row:
            assert w>0
            stop=bisect_right(ends,due)
            weights[stop]+=w
            last.add(stop)
        if min(weights)>start:
            pool|=1<<j
        loads.append(weights)
    cuts=[]
    for lo in sorted(set(first.values())):
        for hi in sorted(last):
            if hi<=lo:
                continue
            cap=prefix[hi]-prefix[lo]
            claim=sorted(((sum(v for b,v in load.items() if b<=hi),1<<j)
                         for j,load in enumerate(loads) if pool>>j&1 and first[j]>=lo),reverse=True)
            claim=[(w,u) for w,u in claim if w]
            if sum(w for w,u in claim)>cap:
                cuts.append((cap,claim))
    cuts.sort(key=lambda item:len(item[1]))

    @lru_cache(None)
    def best(mask):
        # A minimal overloaded prefix must lose at least one member.
        # The largest number that can fit bounds this branch from above.
        for cap,costs in cuts:
            group=[]
            total=0
            for w,u in costs:
                if u&mask:
                    total+=w
                    group.append(u)
                    if total>cap:
                        answer=0
                        for drop in group:
                            trial=best(mask^drop)
                            if trial.bit_count()>answer.bit_count():
                                answer=trial
                            if answer.bit_count()+1==mask.bit_count():
                                break
                        return answer
        return mask
    witness=best(pool)
    assert edf(tasks,supply,witness)
    best.cache_clear()
    return witness


def check():
    g=random.Random(20261213)
    for _ in range(160):
        supply=[(t,t+1,g.randrange(5)) for t in range(g.randrange(1,12))]
        tasks=[]
        for j in range(g.randrange(1,9)):
            a=g.randrange(10)/2
            tasks.append([(a,a+q+1,g.randint(1,4)) for q in range(g.randint(1,4))])
        opt=select(tasks,supply).bit_count()
        brute=max(m.bit_count() for m in range(1<<len(tasks)) if edf(tasks,supply,m))
        assert opt==brute
    return 160


def evaluate(root):
    count=check()
    cases=json.loads((root/"live_gaps.json").read_text())["cases"]
    result=[]
    for c in cases:
        d=json.loads((root/f'traffic{c["batch"]}.json').read_text())
        r,=[v for v in d["runs"] if v["arm"]=="slots" and v["rep"]==c["rep"]]
        steps=[(t,end,32-sum(k for i,p,k in rows)) for t,ops,_,_,masks,rows,end in r["events"] if rows]
        missed=[z for z in c["jobs"] if z["demand"]>0]
        tasks=[]
        for z in missed:
            j=z["id"]
            arrival=d["arrivals"][j]
            assert z["failed"] and z["arrival"]==arrival
            work=[4-v for v in d["initial"][j]]
            work.extend([4]*max(0,z["demand"]-len(work)))
            tasks.append([(arrival,arrival+500+100*k,w) for k,w in enumerate(work[:z["demand"]])])
            assert sum(w for a,b,w in tasks[-1])==z["work"][-1]
        results={}
        for mode in MODES:
            if type(mode)==str:
                gaps=Counter(x["step"]+1 for x in c["windows"] if x["gap"]>=int(mode[-1]))
                supply=[(steps[u-1][0],end,min(gaps[u],k)) for u,(t,end,k) in enumerate(steps) if u]
            else:
                supply=[(t,end,min(mode,k)) for t,end,k in steps]
            mask=select(tasks,supply)
            possible=[z["id"] for i,z in enumerate(missed) if mask>>i&1]
            results[mode]=dict(maximum=len(possible),one_optimum=possible,capacity=sum(k for _,_,k in supply))
        numbers=[results[h]["maximum"] for h in MODES[2:]]
        assert numbers==sorted(numbers)
        assert results["gap3"]["maximum"]<=results["gap2"]["maximum"]<=numbers[-1]
        result.append(dict(batch=c["batch"],rep=c["rep"],missed=len(tasks),plans=results))
    return dict(small_checks=count,runs=result)


def display(d):
    print("| 批次 | 正反序 | 迟入场 | 借 3 步 | 借 2 步 | 1 段 | 2 段 | 3 段 | 4 段 | 6 段 | 8 段 | 12 段 | 全部空行 |")
    print("|---|"+"---:|"*12)
    def show(label,rows):
        print("| "+label+" | "+str(sum(x["missed"] for x in rows))+" | "+
              " | ".join(str(sum(x["plans"][h]["maximum"] for x in rows)) for h in MODES)+" |")
    for r in d["runs"]:
        show(str(r["batch"])+" | "+("正" if not r["rep"] else "反"),[r])
    show("83–84 | 合计",d["runs"][2:])


if __name__=="__main__":
    d=evaluate(Path(sys.argv[1]))
    if "--table" in sys.argv:
        display(d)
    else:
        print(json.dumps(d,indent=2))
