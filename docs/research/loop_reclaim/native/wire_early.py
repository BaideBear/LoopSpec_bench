"""Separate measured pre-issue delivery from optimistic dependence on saved depths."""
from pathlib import Path
import sys
import json
from eot_inputs import digest
from wire_limit import ceiling,required
from wire_demand import bound
from wire_live_audit import sizes

USERS=tuple(range(8,24))


def inspect(data,r,sample):
    # Same host monotonic clock for outputs and actual issue starts.
    # A launch is only a lower bound on device readiness.
    issued={(j,b):start for (j,b,*_),(offer,start,stop,volume)
            in zip(r["transfers"],r["issues"],strict=True) if b>=0}
    assert len(issued)==64
    # "done" is the number of consecutively ready band tickets as seen
    # when graph work is selected. It excludes private transactions.
    launched=[]
    partial=[]
    total=0
    for now,entered,done,moves,rows,end,marked in r["events"]:
        assert 0<=done<=len(launched)
        launched.extend(moves)
        for j,lane,p,k in rows:
            if j>=8 and k:
                total+=k
                ready=sorted(b for user,b,slot in launched[:done] if user==j)
                assert set(p[:k])<=set(ready) and len(ready)<=4
                if len(ready)<4:
                    first=r["times"][j][0]==end
                    assert not first or p[0]==3
                    partial.append(dict(j=j,time=end,path=p,ready=ready,k=k,first=first))
    assert len(launched)==64 and total>0
    records=[]
    for j in USERS:
        ts=r["times"][j]
        arrival=data["arrivals"][j]
        d=data["initial"][j]
        last=max(issued[j,b] for b in range(4))
        for b,i in required(d,len(ts)).items():
            assert issued[j,b]<=ts[i]
        count=sum(t<last for t in ts)
        # If all output release is held to the final launch, any late
        # output implies a late first. This does not change scheduling.
        ok=all(t<=arrival+500+i*100 for i,t in enumerate(ts))
        assert ok==(j in sample["passed"])
        records.append(dict(user=j,path=d,first=ts[0]-arrival,last=last-arrival,n=count,
                            lead=max(0,last-ts[0]),hit=ok,
                            would_fail=ok and last>arrival+500))
    before={x["j"] for x in partial if x["first"]}
    assert all(x["user"] in before for x in records if x["n"])
    return dict(partial=partial,rows=total,partial_users=len({x["j"] for x in partial}),
                partial_rows=sum(x["k"] for x in partial),partial_first=len(before),
                partial_drafts=sum(x["k"]-1 for x in partial),policy=r["policy"],rate=r["rate"],records=records,
                early=sum(x["n"]>0 for x in records),tokens=sum(x["n"] for x in records),
                worst_lead=max(x["lead"] for x in records),hits=sample["cold_hits"],
                lost=sum(x["would_fail"] for x in records))


def analysis(root,tag):
    f=root/f"wire{tag}.json"
    data=json.loads(f.read_text())
    audit=json.loads((root/f"wire{tag}_audit.json").read_text())
    assert digest(f)==audit["sha256"] and audit["file"]==f.name
    observed=[]
    for r,s in zip(data["runs"],audit["samples"],strict=True):
        assert (r["policy"],r["rate"])==(s["arm"],s["cap"])
        observed.append(inspect(data,r,s))
    sz=sizes(data)
    at=data["arrivals"]
    target,=[r for r in data["runs"] if r["rate"]==20 and r["policy"]=="delta"]
    controls=[]
    for mode in ("kv","exp","delta"):
        for level in ("all","root","path"):
            # Only loop bytes. No unsupported estimate for the cost of
            # creating, saving, or discarding any paused state.
            jobs=[]
            deliveries=[]
            for j in USERS:
                path=data["initial"][j]
                p={"all":[0],"root":path[:1],"path":path}[level]
                for b,i in required(p,len(data["reference"][j])).items():
                    v=sz[j,b,mode]
                    jobs.append((j,at[j],at[j]+500+100*i,v))
                    deliveries.append((at[j],target["times"][j][i],v))
            controls.append(dict(policy=mode,level=level,
                    upper=ceiling(USERS,jobs,20)["upper"],
                    all_slo=bound([(a,d,v) for j,a,d,v in jobs])["gbs"],
                    delivered=bound(deliveries)["gbs"]))
        rows=controls[-3:]
        for before,after in zip(rows,rows[1:]):
            assert before["upper"]<=after["upper"]
            for item in ("all_slo","delivered"):
                assert before[item]>=after[item]-1e-7
    return dict(tag=tag,sha256=audit["sha256"],observed=observed,controls=controls)


def table(results):
    print("# 提交完最后一段前，实际交付了多少个 R32 输出\n")
    print("仅统计 16 位新到用户。最后发起取四个循环段中最晚的主机发起时刻，与输出共用主机时钟。")
    print("推迟损失只把交付推迟到最后发起，其他时刻不变，不重跑计算或调度。")
    for data in results:
        print("\n## "+data["tag"]+"\n")
        print("| 主机限额 | 方法 | 提前用户 | 提前输出 | 最大提前 ms | 原达标 | 推迟损失 |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for r in sorted(data["observed"],key=lambda x:(-x["rate"],x["policy"])):
            lim="20 GB/s" if r["rate"] else "不限速"
            print(f'| {lim} | {r["policy"]} | {r["early"]} | {r["tokens"]} | {r["worst_lead"]:.1f} | '
                  f'{r["hits"]} | {r["lost"]} |')
        print("\n### 选取图步时，调度器尚未观察到四段全部就绪\n")
        print("按实际获行计算，后继行不含每人的根。图执行时其他传输仍可能完成。\n")
        print("| 主机限额 | 方法 | 部分就绪时执行的用户 | 执行行 / 新到总行 | 其中后继行 | 在这类图步首发的用户 |")
        print("|---|---|---:|---:|---:|---:|")
        for r in sorted(data["observed"],key=lambda x:(-x["rate"],x["policy"])):
            lim="20 GB/s" if r["rate"] else "不限速"
            print(f'| {lim} | {r["policy"]} | {r["partial_users"]} | {r["partial_rows"]}/{r["rows"]} | '
                  f'{r["partial_drafts"]} | {r["partial_first"]} |')
        print("\n### 只改变乐观依赖关系时的必要条件\n")
        print("all 要求首项前提交全部段。root 仅保留根进度。path 保留暂停链上所有位置。")
        print("只计循环段，忽略私有交易。两列速率均为 GB/s 下界，按人数计的上界采用 20 GB/s。\n")
        print("| 表示 | 假设 | 新到达标上界 | 16 人均达标所需 | 匹配差分 KV 逐项交付所需 |")
        print("|---|---|---:|---:|---:|")
        for x in data["controls"]:
            print(f'| {x["policy"]} | {x["level"]} | {x["upper"]} | '
                  f'{x["all_slo"]:.3f} | {x["delivered"]:.3f} |')


if __name__=="__main__":
    rows=[analysis(Path(sys.argv[1]),t) for t in sys.argv[2:] if t!="--table"]
    assert rows
    if "--table" in sys.argv:
        table(rows)
    else:
        print(json.dumps(rows,indent=2))
