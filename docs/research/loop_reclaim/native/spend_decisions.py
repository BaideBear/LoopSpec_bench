"""One decision at a time, always reset to the measured state after comparison."""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import json
import sys
from audit_spend import projected
from spend_policy import Cache,admissions
from spend_admit import latest_two


def trace(d,r):
    assert r["arm"] in ("spend","lru20")
    cache=Cache(r["arm"])
    alt="lru20" if r["arm"]=="spend" else "spend"
    left=d["work"][:]
    a=d["arrivals"]
    arrived=set(range(8))
    c=Counter()
    details=[]
    dt=d["cfg"]["tick_ms"]
    for tick,(now,ent,done,moves,rows,end) in enumerate(r["events"],1):
        active=[j for j,l,p,k in rows]
        for j in {j for j,b in cache.owner}-set(active):
            cache.retire(j)
        q=sorted(j for j,t in enumerate(a) if t<=now and j not in arrived)
        paths={j:d["initial"][j] for j in q}
        paths.update({j:p for j,l,p,k in rows})
        if ent:
            base=[j for j in active if j not in ent]
            def key(j,second):
                if now-a[j]>=1250:
                    return 0,a[j],j
                p=paths[j]
                due=latest_two(p,a[j],dt) if second else a[j]+500-(5-p[0])*dt
                cost=4*left[j]-sum(p)
                return (1,due,cost,a[j],j) if now<=due else (3,cost,a[j],j)
            assert ent==sorted(q,key=lambda j:key(j,True))[:len(ent)]
            c["entries"]+=len(ent)
            c["second_changes"]+=len(set(ent)-set(sorted(q,key=lambda j:key(j,False))[:len(ent)]))
            c["second_order"]+=int(ent!=sorted(q,key=lambda j:key(j,False))[:len(ent)])
            c["second_tightens"]+=sum(latest_two(paths[j],a[j],dt)<a[j]+500-(5-paths[j][0])*dt for j in ent)
            for mode in ("old20","plain20"):
                other=admissions(mode,now,base,paths,left,q,a,d["cfg"])
                c[mode]+=len(set(ent)-set(other))
            arrived.update(ent)
        counts={j:k for j,l,p,k in rows}
        assert counts==cache.allocate(active,paths,cache.ready(active,done),left)
        other=deepcopy(cache)
        other.arm=alt
        alt_moves=other.plan(active,paths,left,counts,done)
        old_len=len(cache.drops)
        paid=len(cache.charged)
        assert moves==cache.plan(active,paths,left,counts,done)
        extra=len(cache.charged)-paid
        if extra:
            c["payments"]+=extra
            c["paid_steps"]+=1
            actual=cache.drops[old_len:]
            shadow=other.drops[old_len:]
            # Count distinct physical donor changes at a fixed request and
            # depth. Two different victims can still allow the same loads.
            diff=len(set(map(tuple,actual))-set(map(tuple,shadow)))
            assert diff<=extra
            c["different"]+=diff
            details.append(dict(tick=tick,selected=actual,alternative=shadow,delta=diff))
        else:
            assert moves==alt_moves
        for j,l,p,k in rows:
            nxt=projected(p,k,left[j])
            left[j]-=int(k>0 and p[0]==3)
            emitted=d["work"][j]-left[j]
            for i,b in enumerate(nxt):
                if emitted+i>=2 or (j,b) in cache.owner:
                    continue
                c["missing"]+=1
                c["missing_root"]+=int(i==0)
                if len(cache.charged)>=(len(arrived)-8)//2:
                    c["budget"]+=1
                elif cache.serial-done>=2:
                    c["inflight"]+=1
                else:
                    c["no_donor"]+=1
    assert len(arrived)==48 and not any(left) and len(cache.charged)==c["payments"]
    return dict(arm=r["arm"],rep=r["rep"],counters=dict(c),steps=details)


def inspect(root,last):
    return [dict(batch=n,**trace(d,r)) for n in range(91,last+1)
            for d in [json.loads((root/f"traffic{n}.json").read_text())]
            for r in d["runs"] if r["arm"] in ("spend","lru20")]


def show(rows):
    print("| 批次 | 方法 | 次项收紧 / 换人 | 换人对原准入 / 固定三步 | 活跃覆盖 / 改变借出段 | 预测缺段 / 其中根 | 额度耗尽 / 传输排队 / 无可借 |")
    print("|---|---|---:|---:|---:|---:|")
    for n in sorted({r["batch"] for r in rows}):
        for k in ("spend","lru20"):
            v=sum((Counter(r["counters"]) for r in rows if r["batch"]==n and r["arm"]==k),Counter())
            print(f'| {n} | {k} | {v["second_tightens"]} / {v["second_changes"]} | {v["old20"]} / {v["plain20"]} | '
                  f'{v["payments"]} / {v["different"]} | {v["missing"]} / {v["missing_root"]} | '
                  f'{v["budget"]} / {v["inflight"]} / {v["no_donor"]} |')


if __name__=="__main__":
    result=inspect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(result)
    else:
        print(json.dumps(result,indent=2))
