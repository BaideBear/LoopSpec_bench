"""Enumerate tail states and charge each possible reload to its first invalidation."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import sys
from audit_chain_runtime import update
from lease_index import Paths


def choices(d,left,p):
    # A stalled request cannot change its depths or incur a second
    # invalidation. Enumerate every nonempty prefix and first changed edge.
    for k in range(1,len(p)+1):
        for fail in [None,*range(min(k,len(p)-1))]:
            ds=[b+int(i<k) for i,b in enumerate(p)]
            if fail is not None:
                ds=ds[:fail+1]+[0]
            elif k==len(p)<left:
                ds.append(0)
            shift=int(ds[0]==d)
            q=tuple(ds[shift:])
            assert len(p)<=left and left>=shift
            assert len(q)<=left-shift and bool(q)==bool(left-shift)
            assert all(0<=b<d for b in q) and q==tuple(sorted(set(q),reverse=True))
            if d==4:
                # Compare to the independent greedy log decoder.
                y=list(range(1,k+1))
                if fail is not None:
                    y[fail]=-1
                path,_,out,_,bad=update(list(range(len(p))),list(p),list(range(k)),y,0,left)
                assert tuple(path)==q and len(out)==shift and bad==(fail is not None)
            charge=p[-1] if fail is not None and left==len(p) else 0
            yield k,fail,left-shift,q,charge


def bound(d):
    counts=Counter()
    @lru_cache(None)
    def solve(left,p):
        if not left:
            return 0,[]
        counts["states"]+=1
        best=-1
        for k,fail,nxt,q,charge in choices(d,left,p):
            counts["transitions"]+=1
            value,path=solve(nxt,q)
            if charge+value>best:
                best=charge+value
                take=[dict(left=left,depths=list(p),width=k,fail=fail,charge=charge)]+path
        return best,take
    optimum=max(solve(left,tuple(reversed(p)))[0]
                for left in range(1,d+1)
                for m in range(1,left+1)
                for p in combinations(range(d),m))
    start,witness=solve(d,(0,))
    formula=(d-1)*(d-2)//2
    assert optimum==start==formula
    solve.cache_clear()
    return dict(bands=d,**counts,maximum=optimum,formula=formula,witness=witness)


def trace(d,r):
    s=Paths(d)
    pending={}
    # Each charge is held for a single evicted copy until that exact
    # (user,band) is restored. A later mismatch cannot charge it twice.
    assigned={}
    observed=Counter()
    caps=Counter()
    per_level=Counter()
    by_depth=Counter()
    dt=iter(r["drops"])
    drop=next(dt,None)
    pred=iter(r["preds"])
    for tick,(t,ent,done,moves,rows,end) in enumerate(r["events"],1):
        while drop is not None and drop[0]==tick:
            _,j,b,slot,u,h=drop
            assert (j,b) not in pending and [u,h,slot] in moves
            assert len(s.p[j])==s.left[j] and b<min(s.p[j])
            pending[j,b]=tick
            drop=next(dt,None)
        for j,b,slot in moves:
            if (j,b) in pending:
                origin,when,level=assigned.pop((j,b))
                assert origin==pending.pop((j,b)) and origin<=when<tick
                assert level>=2 and b<=1
                observed[j]+=1
                by_depth[b]+=1
        if not any(k for j,l,p,k in rows):
            continue
        ys=iter(next(pred))
        for j,l,p,k in rows:
            assert p==s.p[j]
            if k:
                old=s.errors
                left=s.left[j]
                s.step(j,[next(ys) for _ in range(k)],end)
                if s.errors>old:
                    fee=p[-1] if len(p)==left else 0
                    per_level[j,left]+=fee
                    caps[j]+=fee
                    billed=0
                    for key,origin in pending.items():
                        if key[0]==j and key not in assigned:
                            assert key[1]<fee
                            assigned[key]=(origin,tick,left)
                            billed+=1
                    assert billed<=fee
        assert next(ys,None) is None
    s.check()
    assert next(pred,None) is None and drop is None
    assert sum(observed.values())==r["reloads"]
    assert all(v<=max(0,4-left) for (j,left),v in per_level.items())
    assert all(observed[j]<=caps[j]<=3 for j in s.p)
    return dict(arm=r["arm"],rep=r["rep"],reloads=r["reloads"],
                distribution=[sum(observed[j]==k for j in s.p) for k in range(4)],
                by_depth=[by_depth[b] for b in range(4)],potential=sum(caps.values()),
                charges=[caps[j] for j in s.p],used=[observed[j] for j in s.p])


def report(root,last):
    rows=[]
    for n in range(88,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["status"]=="ok"
        for r in d["runs"]:
            if r["arm"] in ("lease","both","guard_both"):
                rows.append(dict(batch=n,**trace(d,r)))
    return dict(bands=[bound(d) for d in range(2,10)],runs=rows)


def table(data):
    print("| 循环段数 | 尾部状态 | 推进和纠错分支 | 最坏计费 | 公式 |")
    print("|---:|---:|---:|---:|---:|")
    for x in data["bands"]:
        print(f'| {x["bands"]} | {x["states"]} | {x["transitions"]} | {x["maximum"]} | {x["formula"]} |')
    print()
    print("| 批次 | 方案 | 纠错允许的重载上限总数 | 实际重载 | 重载 0 / 1 / 2 / 3 次的会话数 | 各段重载 0 / 1 / 2 / 3 |")
    print("|---|---|---:|---:|---:|---:|")
    for n in sorted({x["batch"] for x in data["runs"]}):
        for arm in ("lease","both","guard_both"):
            rows=[x for x in data["runs"] if x["batch"]==n and x["arm"]==arm]
            assert len(rows)==2
            def add(k):
                return " / ".join(str(sum(x[k][i] for x in rows)) for i in range(4))
            print(f'| {n} | {arm} | {sum(x["potential"] for x in rows)} | {sum(x["reloads"] for x in rows)} | '
                  f'{add("distribution")} | {add("by_depth")} |')


if __name__=="__main__":
    data=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
