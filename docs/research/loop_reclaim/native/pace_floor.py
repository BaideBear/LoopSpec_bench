"""Fixed-graph, future-aware residence bounds. No simulation of faster token delivery."""
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
import json
import sys


def optimal(initial,reads,slots):
    # Each graph's set must fit simultaneously. Only expel nonreaders.
    visits=defaultdict(list)
    for i,keys in enumerate(reads):
        for key in keys:
            visits[key].append(i)
    def future(key,i):
        xs=visits[key]
        n=bisect_right(xs,i)
        return xs[n] if n<len(xs) else len(reads)
    hold=set(initial)
    seen=set(initial)
    reloaded=[]
    for i,keys in enumerate(reads):
        enter=keys-hold
        reloaded.extend((i,k) for k in sorted(enter&seen))
        seen.update(enter)
        excess=max(0,len(hold)+len(enter)-slots)
        drop=sorted(hold-keys,key=lambda k:(future(k,i),k),reverse=True)[:excess]
        hold.difference_update(drop)
        hold.update(enter)
        assert keys<=hold and len(hold)<=slots
    return reloaded


def certify():
    # Exhaustive minimum using all legal survivor subsets, for short
    # sequences of simultaneous reads with both full and sparse graphs.
    cases=0
    for slots in (1,2,3):
        universe=range(4)
        patterns=[frozenset(k) for n in range(1,slots+1) for k in combinations(universe,n)]
        initial=frozenset(range(slots))
        @lru_cache(None)
        def solve(hold,trace):
            if not trace:
                return 0
            need=trace[0]
            spare=hold-need
            keep=min(len(spare),slots-len(need))
            return len(need-hold)+min(solve(need|frozenset(rest),trace[1:]) for rest in combinations(spare,keep))
        for trace in product(patterns,repeat=4):
            lower=solve(initial,trace)-len(frozenset.union(*trace)-initial)
            assert len(optimal(initial,trace,slots))==lower
            cases+=1
    return cases


def trace(r):
    initial={(j,b) for j in range(8) for b in range(4)}
    reads=[]
    admissions={}
    offered={}
    seen=set(initial)
    served=defaultdict(list)
    transfers=[]
    hidden_window=[]
    for i,(now,joined,done,loads,rows,end,marked) in enumerate(r["events"]):
        for j in joined:
            admissions[j]=i
        for j,b,s in loads:
            offered.setdefault((j,b),i)
            transfers.append((j,b))
        keys={(j,b) for j,lane,path,k in rows for b in path[:k]}
        assert len(keys)==sum(k for _,_,_,k in rows)<=32
        reads.append(keys)
        for key in keys:
            served[key].append(i)
            if key not in seen:
                assert admissions[key[0]]<=offered[key]<i
                hidden_window.append([i-offered[key],now-r["events"][offered[key]][0]])
                seen.add(key)
    assert len(transfers)-len(set(transfers)-initial)==r["reloads"]
    assert seen-initial<=offered.keys()
    best=optimal(initial,reads,36)
    assert len(best)<=r["reloads"]
    # Optimistic full-size residence: even first transfers happen on
    # demand. Keep a once-read band until the last actual read.
    shape=[]
    for i,keys in enumerate(reads):
        live={k for k,ts in served.items() if ts[-1]>=i and (k in initial or ts[0]<=i)}
        # If all eventual readers were uploaded at first offer as
        # activations, how much additional room before their first read?
        early={k for k,ts in served.items() if k not in initial and offered[k]<=i<ts[0]}
        assert keys<=live and not live&early
        # The half-band lower bound even allows hiding an already used
        # band again between reads free of charge, with no workspace.
        shape.append([len(keys),len(live),len(early),(len(live)+len(keys))/2,
                      len(live)+len(early)/2,len(live)+len(early)])
    assert any(s[1]>36 for s in shape)==bool(best)
    return dict(mode=r["arm"],cap=r["rate"],rep=r["rep"],events=len(reads),reloads=r["reloads"],
        best=len(best),reload_events=best,unused=len(set(transfers)-seen),
        over=sum(s[1]>36 for s in shape),peak=max(s[1] for s in shape),
        compressed=sum(s[3]>36 for s in shape),peak_compressed=max(s[3] for s in shape),
        first_hidden=sum(s[4]>36 for s in shape),first_full=sum(s[5]>36 for s in shape),
        # Marginal effect of hiding only future first reads.
        rescue=sum(s[5]>36>=s[4] for s in shape),
        first_reads=len(hidden_window),gaps={str(t):sum(x[1]>=t for x in hidden_window) for t in (10,20,40,80)},
        gaps_in_steps={str(t):sum(x[0]>=t for x in hidden_window) for t in (1,2,3,4)},shape=shape)


def audit(root):
    runs=[]
    for n in (95,96):
        d=json.loads((root/f"pace{n}.json").read_text())
        assert d["status"]=="ok" and len(d["runs"])==24
        for r in d["runs"]:
            runs.append(dict(batch=n,**trace(r)))
    summary=[]
    for cap in (0,32,20):
        for m in ("nine","last","seal","free"):
            rows=[x for x in runs if x["cap"]==cap and x["mode"]==m]
            assert len(rows)==4
            summary.append(dict(cap=cap,mode=m,peak=max(x["peak"] for x in rows),
                peak_compressed=max(x["peak_compressed"] for x in rows),
                **{k:sum(x[k] for x in rows) for k in ("events","reloads","best","unused","over","compressed",
                                                    "first_hidden","first_full","rescue","first_reads")},
                gaps_in_steps=[sum(x["gaps_in_steps"][str(t)] for x in rows) for t in (1,2,3,4)],
                gaps=[sum(x["gaps"][str(t)] for x in rows) for t in (10,20,40,80)]))
    return dict(summary=summary,runs=runs)


def show(d):
    print("| 限额 GB/s | 策略 | 总步数 | 实际重载 | 最少重载 | 容量峰值 | 仅必需时装入仍超限 | 首次提交即装满时超限 | 延迟展开后超限 | 可挽回步数 | 理想反复压缩超限 |")
    print("|---:|---|"+"---:|"*9)
    for x in d["summary"]:
        print(f'| {x["cap"] or "无"} | {x["mode"]} | '+" | ".join(str(x[k]) for k in
            ("events","reloads","best","peak","over","first_full","first_hidden","rescue","compressed"))+" |")
    print("\n| 限额 GB/s | 策略 | 新段首读 | 首次提交决策到首读决策至少 1 / 2 / 3 / 4 步 | 至少 10 / 20 / 40 / 80 ms | 从未读的不同段 |")
    print("|---:|---|---:|---:|---:|---:|")
    for x in d["summary"]:
        steps=" / ".join(map(str,x["gaps_in_steps"]))
        ms=" / ".join(map(str,x["gaps"]))
        print(f'| {x["cap"] or "无"} | {x["mode"]} | {x["first_reads"]} | {steps} | {ms} | {x["unused"]} |')


if __name__=="__main__":
    if "--test" in sys.argv:
        print("DP checks",certify())
    else:
        d=audit(Path(sys.argv[1]))
        if "--table" in sys.argv:
            show(d)
        else:
            print(json.dumps(d,separators=(",",":")))
