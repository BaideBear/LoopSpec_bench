"""How much upload can eviction alone remove on the same *measured* graphs?"""
from collections import Counter,defaultdict,deque
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import random
import sys


def simulate(requests,cap,resident,policy="future"):
    # Sets must be resident together. No prefetch latency or copy bandwidth.
    times=defaultdict(deque)
    for i,needed in enumerate(requests):
        assert len(needed)<=cap
        for k in needed:
            times[k].append(i)
    seen={k:-1 for k in resident}
    loads=0
    for i,needed in enumerate(requests):
        for key in needed:
            assert times[key].popleft()==i
        loads+=len(needed-seen.keys())
        seen.update({k:i for k in needed})
        excess=len(seen)-cap
        if excess>0:
            choices=set(seen)-needed
            if policy=="future":
                victims=sorted(choices,key=lambda k:(times[k][0] if times[k] else len(requests),k),reverse=True)
            else:
                assert policy=="lru"
                victims=sorted(choices,key=lambda k:(seen[k],k))
            assert len(victims)>=excess
            for key in victims[:excess]:
                del seen[key]
    return loads


def check():
    g=random.Random(993)
    for _ in range(256):
        cap=g.randrange(1,6)
        universe=range(cap+3)
        resident=frozenset(g.sample(universe,cap))
        requests=[set(g.sample(universe,g.randint(1,cap))) for _ in range(g.randint(1,10))]
        @lru_cache(None)
        def cost(i,available):
            if i==len(requests):
                return 0
            needed=requests[i]
            keep=available-needed
            return len(needed-available)+min(cost(i+1,frozenset(needed.union(choice)))
                    for choice in combinations(keep,cap-len(needed)))
        assert simulate(requests,cap,resident)==cost(0,resident)
        cost.cache_clear()
    return 256


def inspect(r):
    ready={(i,b) for i in range(8) for b in range(4)}
    uploaded=ready.copy()
    reads=[]
    # Count replacement periods that end before the first read, and
    # first blocked roots. A block can be readiness or policy induced.
    unused=set()
    physical={i:(i//4,i%4) for i in range(32)}
    issues=Counter()
    later=defaultdict(list)
    pairs=[]
    seen={}
    for tick,(t,entries,done,moves,rows,end) in enumerate(r["events"]):
        need=set()
        for j,i,path,k in rows:
            if k==0:
                key=j,path[0]
                issues["blocked"]+=1
                if key not in seen and key not in ready:
                    issues["waiting_first_load"]+=1
                elif key in seen and seen[key] is None:
                    issues["evicted_root"]+=1
                elif key in seen and seen[key]>=done:
                    issues["pending_root"]+=1
                else:
                    raise AssertionError((r["arm"],tick,j,key,done))
            for b in path[:k]:
                need.add((j,b))
                unused.discard((j,b))
                later[j,b].append(len(reads))
        if need:
            reads.append(need)
        for j,b,slot in moves:
            old=physical.get(slot)
            if old is not None:
                assert old not in need
                if old in unused:
                    issues["unused"]+=1
                    unused.remove(old)
                seen[old]=None
                pairs.append((old,len(reads)))
            physical[slot]=(j,b)
            key=j,b
            unused.add(key)
            issues["repeated"]+=int(key in uploaded)
            seen[key]=issues["issued"]
            issues["issued"]+=1
            uploaded.add(key)
    issues["unused"]+=len(unused)
    assert issues["repeated"]==r["reloads"]
    assert len(set.union(*reads))==192
    for old,start in pairs:
        future=next((t for t in later[old] if t>=start),None)
        if future is not None:
            issues["reused"]+=1
            issues["next"]+=int(future==start)
            issues["soon"]+=int(future<start+3)
    assert issues["reused"]<=r["reloads"]
    floor={cap:simulate(reads,cap,ready)-160 for cap in (32,34,35,36,37,38,39,40)}
    blind=simulate(reads,36,ready,"lru")-160
    assert 0==floor[40]<=floor[36]<=min(r["reloads"],blind)
    return dict(mode=r["arm"],rep=r["rep"],actual=r["reloads"],floor=floor,lru=blind,other=dict(issues))


def main(root,last):
    out={"case_checks":check(),"runs":[]}
    for n in range(85,last+1):
        data=json.loads((root/f"traffic{n}.json").read_text())
        assert data["status"]=="ok"
        out["runs"].extend(dict(batch=n,**inspect(r)) for r in data["runs"])
    return out


def show(out):
    print("| 批次 | 方法 | 实际重载 | 同序 LRU | 已知未来 35 / 36 / 37 段 | 装入未读 | 被覆盖后三步内复读 | 根等待次数 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for n in sorted({r["batch"] for r in out["runs"]}):
        for mode in ("twins","lru","pool","guard"):
            rows=[r for r in out["runs"] if (r["batch"],r["mode"])==(n,mode)]
            assert len(rows)==2
            counts=sum((Counter(x["other"]) for x in rows),Counter())
            floor=" / ".join(str(sum(x["floor"][h] for x in rows)) for h in (35,36,37))
            print(f'| {n} | {mode} | {sum(x["actual"] for x in rows)} | {sum(x["lru"] for x in rows)} | '
                  f'{floor} | {counts["unused"]} | {counts["soon"]} | {counts["blocked"]} |')


if __name__=="__main__":
    x=main(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(x)
    else:
        print(json.dumps(x,indent=2))
