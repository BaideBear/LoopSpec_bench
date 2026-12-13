"""Necessary host-issue rates for a fixed, measured first-use calendar.

Units are ms and decimal GB/s. No modeled compute time or predicted throughput.
"""
import json
from itertools import permutations
from pathlib import Path
from random import Random
import sys

from eot_inputs import digest
from wire_live_audit import sizes


def bound(jobs):
    # One issue can extend beyond the interval. Drop its entire size,
    # pessimistically for the bound, regardless of which job really ends last.
    assert jobs and all(a<d and v>0 for a,d,v in jobs)
    best=None
    for lo in sorted({a for a,d,v in jobs}):
        total=largest=count=0
        for a,hi,v in sorted(jobs,key=lambda t:t[1]):
            if a<lo:
                continue
            total+=v
            largest=max(largest,v)
            count+=1
            gbs=(total-largest)/1e6/(hi-lo)
            if best is None or gbs>=best["gbs"]:
                best=dict(gbs=gbs,lo=lo,hi=hi,count=count,total=total,free=largest)
    return best


def test():
    # Exhaustive over orders for each small instance. An earliest issue for
    # this order is optimal. A necessary bound cannot reject a feasible order.
    rng=Random(102)
    feasible=cases=0
    for n in range(1,7):
        for _ in range(50):
            jobs=[]
            for i in range(n):
                t=rng.randrange(10)
                jobs.append((t,t+rng.randrange(1,10),rng.randrange(1,9)*10**6))
            w=bound(jobs)
            brute=0
            for lo,_,_ in jobs:
                for _,hi,_ in jobs:
                    v=[s for a,d,s in jobs if lo<=a and d<=hi]
                    if v:
                        brute=max(brute,(sum(v)-max(v))/1e6/(hi-lo))
            assert brute==w["gbs"]
            for order in permutations(jobs):
                now=0
                cases+=1
                for a,d,v in order:
                    start=max(now,a)
                    if start>d:
                        break
                    now=start+v/1e6
                else:
                    feasible+=1
                    assert w["gbs"]<=1
    assert bound([(1,2,10**9)])["gbs"]==0
    assert bound([(1,2,10**9)]*2)["gbs"]==1000
    print("Checked 300 job sets,",cases,"orders,",feasible,"feasible")


def calendar(r):
    entered={}
    first={}
    for now,users,done,moves,rows,end,marked in r["events"]:
        for j in users:
            assert j not in entered
            entered[j]=now
        for j,lane,path,k in rows:
            if j>=8 and k:
                assert j in entered and k<=len(path)
                # Grant until the END of the graph for host issue, even
                # though the real graph needed its inputs strictly earlier.
                first.setdefault((j,-1),end)
                for b in path[:k]:
                    first.setdefault((j,b),end)
    assert len(entered)==16 and all((j,-1) in first for j in entered)
    return entered,first


def analyze(root,n,o):
    name=f"wire{n}_{o}"
    f=root/(name+".json")
    data=json.loads(f.read_text())
    audit=json.loads((root/(name+"_audit.json")).read_text())
    assert (n,o,digest(f))==(audit["n"],audit["order"],audit["sha256"])
    r,=[x for x in data["runs"] if x["rate"]==20 and x["policy"]=="delta"]
    sz=sizes(data)
    entered,first=calendar(r)
    all_jobs=[((j,b),v,offer,start) for (j,b,slot,v,*_),(offer,start,stop,size) in
              zip(r["transfers"],r["issues"],strict=True)]
    assert len(all_jobs)==len({k for k,*_ in all_jobs})==80
    assert set(first)<={k for k,*_ in all_jobs}
    for key,v,offer,start in all_jobs:
        j,b=key
        assert data["arrivals"][j]<=entered[j]<=offer<=start
        if b>=0:
            assert v==sz[j,b,"delta"]
        if key in first:
            assert start<=first[key]
    def scheme(mask):
        due=0.
        delays=[]
        tasks=[]
        for (j,b),v,offer,actual in all_jobs:
            if b>=0:
                mode="kv" if mask<0 else ("delta" if mask&(1<<b) else "exp")
                v=sz[j,b,mode]
            start=max(offer,due)
            due=start+v/20e6
            if mask==15:
                assert start<=actual+1e-4
            if (j,b) in first:
                end=first[j,b]
                tasks.append((j,b,end,v))
                if b>=0:
                    delays.append(start-end)
        def check(time,skip_private=False):
            return bound([(time[j],end,v) for j,b,end,v in tasks if b>=0 or not skip_private])
        return dict(mask=mask,admit=check(entered),arrival=check(data["arrivals"]),
                    band_only=check(data["arrivals"],True),late=sum(v>1e-4 for v in delays),
                    worst_ms=max(0.,max(delays)),reads=len(delays))
    controls={str(m):scheme(m) for m in range(-1,16)}
    assert controls["15"]["admit"]["gbs"]<=20.00001 and not controls["15"]["late"]
    return dict(name=name,digest=audit["sha256"],controls=controls)


def table(data):
    print("# 固定差分 KV 实测的首读时间，其他格式需要多高的提交速率\n")
    print("允许对传输任意重排。下界单位 GB/s。首读宽限到图步结束。去私有列从请求到达起算并免除私有交易。")
    print("后两列单独限制为实测入队时间、FIFO、20 GB/s，统计最早提交仍迟于首次用段图步结束的循环段。\n")
    print("编号 1、2、3、4 分别指 R1–8、R9–16、R17–24、R25–32。只在列出的段允许逐包择小，其余采用指数 KV。\n")
    for i,batch in enumerate(data):
        if i:
            print()
        print("## "+batch["name"]+"\n")
        print("| 差分段 | 自到达 | 自准入 | 去私有 | FIFO 迟发 | 最大迟发 ms |")
        print("|---|---:|---:|---:|---:|---:|")
        for c in batch["controls"].values():
            m=c["mask"]
            desc={-1:"原始 KV",0:"无"}.get(m," + ".join(str(i+1) for i in range(4) if m>>i&1))
            print(f'| {desc} | {c["arrival"]["gbs"]:.3f} | {c["admit"]["gbs"]:.3f} | '
                  f'{c["band_only"]["gbs"]:.3f} | {c["late"]}/{c["reads"]} | {c["worst_ms"]:.1f} |')


if __name__=="__main__":
    if "--test" in sys.argv:
        test()
    else:
        batches=[analyze(Path(sys.argv[1]),*map(int,arg.split("_"))) for arg in sys.argv[2:] if arg!="--table"]
        assert batches
        if "--table" in sys.argv:
            table(batches)
        else:
            print(json.dumps(batches,indent=2))
