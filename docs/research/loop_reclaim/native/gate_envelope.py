"""Derive latest feasible band issue from output deadlines, without fixing first reads.

Only the measured nonempty graph end calendar is fixed. Disregard admission
slots, batch limits, computation time, rejection, private uploads and FIFO.
"""
from bisect import bisect_right
from itertools import combinations,product
import json
from pathlib import Path
import sys

from eot_inputs import digest
from gate_value import best
from wire_demand import bound
from wire_limit import required,ceiling
from wire_live_audit import sizes,audit_row


def earliest(path,n,ready):
    # Graph steps are one-based. An already-executed band is free.
    first=required(path,n)
    return [max(ready[b]+i-f+3-b for b,f in first.items() if f<=i) for i in range(n)]


def latest(path,targets):
    # Back-propagate the earliest downstream constraint once. The caller
    # discards demands that occur outside its observation window.
    if not targets:
        return {}
    last=targets[:]
    for i in range(len(last)-2,-1,-1):
        last[i]=min(last[i],last[i+1]-1)
    return {b:last[f]-(3-b) for b,f in required(path,len(targets)).items()}


def unit():
    count=tests=0
    for k in range(1,5):
        for p in map(list,combinations(range(3,-1,-1),k)):
            for ready in product(range(1,6),repeat=4):
                n=8
                x=list(p)+[0]*(n-k)
                actual=[]
                for step in range(1,5+n+4):
                    mask=sum(1<<b for b,t in enumerate(ready) if t<=step)
                    x=best(x,mask,"prefix")
                    if x.count(4)>len(actual):
                        assert x.count(4)==len(actual)+1
                        actual.append(step)
                assert earliest(p,n,ready)==actual and len(actual)==n
                count+=1
                # Compare closed-form deadlines to direct forward execution.
                for h in range(1,n+1):
                    for deadlines in (actual[:h],[4+2*i for i in range(h)],[t-1 for t in actual[:h]]):
                        cutoff=latest(p,deadlines)
                        valid=all(ready[b]<=d for b,d in cutoff.items())
                        assert valid==all(a<=d for a,d in zip(actual[:h],deadlines,strict=True))
                        tests+=1
    print("Checked calendar instances",count,"and deadline tests",tests)


def trace_tests(root,tag):
    # Check all gate-free prefix arms, including other representations.
    # Use their own observed output calendars and real per-band sizes.
    d=json.loads((root/(tag+".json")).read_text())
    traces=tickets=outputs=limited=0
    worst=0.
    for r in d["runs"]:
        assert r["checked"] and r["match"] and r["tokens"]==d["reference"]
        calendar=[]
        seen=[]
        for now,entered,done,moves,rows,end,marked in r["events"]:
            if any(k for j,lane,p,k in rows):
                calendar.append(end)
                seen.append(done)
        jobs=[]
        issue={}
        ready={j:{} for j in range(8,24)}
        q=0
        for (j,b,slot,v,*_),(offer,start,stop,size) in zip(r["transfers"],r["issues"],strict=True):
            assert size==v
            if b<0:
                continue
            q+=1
            ready[j][b]=next((i+1 for i,h in enumerate(seen) if h>=q),len(calendar)+1)
            issue[j,b]=(v,start)
        assert q==64
        for j in range(8,24):
            p=d["initial"][j]
            ts=r["times"][j]
            out=[bisect_right(calendar,t) for t in ts]
            assert all(calendar[i-1]==t for i,t in zip(out,ts,strict=True))
            optimistic=earliest(p,len(ts),ready[j])
            assert all(x<=y for x,y in zip(optimistic,out,strict=True))
            for b,i in latest(p,out).items():
                v,start=issue[j,b]
                assert 1<=ready[j][b]<=i and d["arrivals"][j]<=start<=calendar[i-1]
                tickets+=1
                jobs.append((d["arrivals"][j],calendar[i-1],v))
            outputs+=len(ts)
        if r["rate"]:
            w=bound(jobs)
            assert w["gbs"]<=r["rate"]+1e-7
            worst=max(worst,w["gbs"])
            limited+=1
        traces+=1
    return dict(runs=traces,limited=limited,new_user_outputs=outputs,band_checks=tickets,
                highest_lower_bound_gbs=worst)


def report(root,tag):
    f=root/(tag+".json")
    d=json.loads(f.read_text())
    a=json.loads((root/(tag+"_audit.json")).read_text())
    assert a["sha256"]==digest(f) and d["status"]=="ok"
    sz=sizes(d)
    r,=[r for r in d["runs"] if r["policy"]=="delta" and r["rate"]==20]
    x=audit_row(d,r,sz)
    assert json.loads(json.dumps(x)) in a["samples"]
    ends=[end for now,ent,done,moves,rows,end,flags in r["events"] if any(k for j,l,p,k in rows)]
    assert len(ends)==x["graphs"] and ends==sorted(set(ends))
    users=range(8,24)
    at=d["arrivals"]
    issued={(j,b):t for (j,b,*_),(o,t,z,v) in zip(r["transfers"],r["issues"],strict=True)}
    def windows(lag=0,steps=0,slo=False):
        jobs=[]
        for j in users:
            times=r["times"][j]
            if slo:
                times=[at[j]+500+100*i for i in range(len(times))]
            # Censor all targets beyond the last measured graph. They impose
            # no requirement in the bound, even for a user with many outputs.
            deadlines=[bisect_right(ends,t+lag)+steps for t in times if t+lag<=ends[-1]]
            deadlines=[q for q in deadlines if q<=len(ends)]
            for b,k in latest(d["initial"][j],deadlines).items():
                assert k>=1 and ends[k-1]>at[j]
                if not slo:
                    assert issued[j,b]<=ends[k-1]
                jobs.append((j,b,at[j],ends[k-1]))
        return jobs
    def evaluate(jobs,m,limit=False):
        edges=[]
        for j,b,a,t in jobs:
            mode="kv" if m<0 else ("delta" if m>>b&1 else "exp")
            edges.append((j,a,t,sz[j,b,mode]))
        w=bound([e[1:] for e in edges]) if edges else dict(gbs=0)
        result=dict(jobs=len(edges),window=w)
        if limit:
            result.update(ceiling(users,edges,20))
        return result
    def fail(m):
        # Report a witnessed delay on a 0.1 ms grid. Never assume that a
        # non-violating demand test proves schedulability.
        def bad(t):
            return evaluate(windows(lag=t/10),m)["window"]["gbs"]>20+1e-7
        if not bad(0):
            return None
        lo,hi=0,1
        while bad(hi):
            lo,hi=hi,hi*2
        while hi-lo>1:
            mid=(lo+hi)//2
            if bad(mid):
                lo=mid
            else:
                hi=mid
        assert bad(lo) and not bad(hi)
        return dict(excluded_ms=lo/10,first_open_ms=hi/10,
                    witness=evaluate(windows(lag=lo/10),m),
                    open=evaluate(windows(lag=hi/10),m))
    match=windows()
    plus=windows(steps=1)
    slo=windows(slo=True)
    result={}
    for m in range(-1,16):
        result[str(m)]=dict(match=evaluate(match,m,True),one_more=evaluate(plus,m),
                           slo=evaluate(slo,m,True),delay=fail(m))
    assert result["15"]["delay"] is None and result["15"]["slo"]["upper"]>=x["cold_hits"]
    return dict(tag=tag,sha256=a["sha256"],graphs=len(ends),end_ms=ends,deadlines=match,
                one_more=plus,slo=slo,sets=result,coverage=trace_tests(root,tag))


def table(reports):
    print("# 只固定非空图的结束时间，由逐项交付反推各段最迟提交\n")
    print("允许任意准入、无限行、完美草稿，忽略私有传输。禁止到达前预取。每个循环段按原规则整笔提交。")
    print("各速率均为必要下界，单位 GB/s。+1 图允许每项交付晚一个实际图步。")
    print("排除延迟以 0.1 ms 为单位搜索。若为数值，表示即使每项都可推迟这么久，仍无法全部追平。")
    print("最后两列改用首项 500 ms、逐项增加 100 ms 的期限。上界只计 16 位新到用户。")
    print("段号 1 到 4 由浅入深，每段八轮。只有列出的段允许差分，其余使用指数编码。")
    for data in reports:
        print("\n## "+data["tag"]+"\n")
        print("| 差分段 | 追平所需 | +1 图所需 | 排除延迟 ms | 全达标所需 | 20 GB/s 达标上界 |")
        print("|---|---:|---:|---:|---:|---:|")
        for key,x in data["sets"].items():
            m=int(key)
            name={-1:"原始 KV",0:"无"}.get(m," + ".join(str(b+1) for b in range(4) if m>>b&1))
            delay="—" if x["delay"] is None else f'{x["delay"]["excluded_ms"]:.1f}'
            print(f'| {name} | {x["match"]["window"]["gbs"]:.3f} | {x["one_more"]["window"]["gbs"]:.3f} | '
                  f'{delay} | {x["slo"]["window"]["gbs"]:.3f} | {x["slo"]["upper"]} |')


if __name__=="__main__":
    if "--test" in sys.argv:
        unit()
    else:
        reports=[report(Path(sys.argv[1]),tag) for tag in sys.argv[2:] if tag!="--table"]
        if "--table" in sys.argv:
            table(reports)
        else:
            print(json.dumps(reports,indent=2))
