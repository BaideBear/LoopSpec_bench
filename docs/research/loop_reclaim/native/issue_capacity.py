"""Optimistic first-delivery bounds for schedules that always require a full slot.

A free slot may be left idle until an arrival. All eight original sessions
stay in their slots to completion. No host copies, no graph row limit and no
later SLO test are charged. The two clocks answer different questions.
"""
from itertools import combinations,product
from pathlib import Path
import json
import sys
from audit_band import audit
from band_tables import row,short,headers
from relay import BASE


def assign(free,due):
    # token j can start at any time after a slot is available, up to due[j].
    # Sort deadlines. Earlier requests that are already too late cannot use
    # any remaining vacancy. Otherwise consume the first free slot.
    slots=sorted(free)
    results={}
    for j in sorted(due,key=lambda j:(due[j],j)):
        i=len(results)
        if i==len(slots):
            break
        if slots[i]<=due[j]:
            results[str(j)]=slots[i]
    return results


def model(d,dt):
    # Conditional model. Every 8-loop step takes at least dt ms and the
    # backend commits at most one output per stream per step. A stream with
    # w outputs left and oldest candidate at depth k needs >= w+3-k steps.
    k=[p[0] for p in d["initial"]]
    duration=[(w+3-t)*dt for w,t in zip(d["work"],k,strict=True)]
    arrivals=d["arrivals"]
    due={j:a+500-(4-k[j])*dt for j,a in enumerate(arrivals) if j>=8 and (4-k[j])*dt<=500}
    # Relax every successor to the fastest new stream, even if its real
    # arrival is later, and allow that stream to be cloned without limit.
    fastest=min(duration[8:])
    times=sorted(t+i*fastest for t in duration[:8] for i in range(len(due)))[:len(due)]
    jobs=assign(times,due)
    return dict(upper=len(jobs),times=times,matched=jobs,fastest=fastest)


def clock(d,r,v):
    # On the recorded sequence of full-slot releases, allow instantaneous
    # first output, arbitrary reordering, and idling for a later arrival.
    deadlines={j:t+500 for j,t in enumerate(d["arrivals"]) if j>=8}
    releases=sorted(ts[-1] for ts in r["times"])
    jobs=assign(releases,deadlines)
    times=[end-now for now,_,_,_,_,rows,end in r["events"] if rows]
    assert min(times)>0
    received=sum(ts[0]<=deadlines[j] for j,ts in enumerate(r["times"]) if j>=8)
    passed=v["new_passed"]
    assert passed<=received
    admit={j:now for now,ops,*_ in r["events"] for i,j,*tag in ops if i<8}
    assert sorted(admit)==sorted(deadlines)
    assert all(t<=a for t,a in zip(releases,sorted(admit.values())))
    if not v["advanced"]:
        assert received<=len(jobs)
    if r["arm"] in (BASE[0],"ticket","prefetch"):
        assert received<=model(d,min(times))["upper"]
    return dict(rep=r["rep"],first=received,passed=passed,upper=len(jobs),
                releases=releases,assignment=jobs,min_step=min(times),
                passed_before_full=sum(v["times"][j] and r["times"][j][0]<admit[j] for j in deadlines),
                missed_deadline_before_full=sum(v["times"][j] and admit[j]>deadlines[j] for j in deadlines))


def test():
    for m in range(4):
        for free in product(range(3),repeat=m):
            for due in product(range(3),repeat=3):
                expected=0
                for k in range(1,min(m,len(due))+1):
                    if any(all(i<=j for i,j in zip(sorted(free)[:k],sorted(p)))
                           for p in combinations(due,k)):
                        expected=k
                assert len(assign(free,dict(enumerate(due))))==expected
    assert assign([1,3],{4:0,5:1,6:3})=={"5":1,"6":3}


def report(root,last):
    test()
    assert 57<=last<=60
    out={}
    for n in range(57,last+1):
        path=root/f"traffic{n}.json"
        d=json.loads(path.read_bytes())
        a=audit(path)
        assert a==json.loads((root/f"traffic{n}_audit.json").read_text())
        runs={}
        for r in d["runs"]:
            k=r["arm"]
            if k==BASE[1]:
                continue
            runs.setdefault(k,[]).append(clock(d,r,a["arms"][k][r["rep"]]))
        floor=min(v["min_step"] for rows in runs.values() for v in rows)
        upper=max(v["upper"] for rows in runs.values() for v in rows)
        assert len(runs["joint_fifo"])==2
        out[str(n)]=dict(clocks=runs,floor=floor,largest_calendar_bound=upper,
               floor_bound=model(d,floor),assumptions={str(dt):model(d,dt) for dt in (25,30,35,37,38,39,40,41,42,45)})
    return out


def table(doc):
    out=["# 没有提前执行时，重排次序能解释多少达标请求","",
         "[假设与推导](issue_capacity.md) · [时刻和匹配明细](issue_capacity.json) · [复算程序](issue_capacity.py)","",
         "只计每轮新到的 16 条请求。实测列要求整条流达标，上界列仅要求首项达标。"
         "每条对照都允许忽略传输及全部后续间隔限制，原有 8 条必须在完整槽持续到结束。","",
         "## 固定各次运行的完整槽释放时刻",""]
    out+=headers("批次 方案 实测首项达标 实测全程达标 固定时刻上界 达标且分槽晚于首项时限 实测最短步ms".split())
    for n,b in doc.items():
        for name,runs in b["clocks"].items():
            out.append(row(n,short(name),*("、".join(str(v[k]) for v in runs)
                           for k in ("first","passed","upper","missed_deadline_before_full")),
                           "、".join(f'{v["min_step"]:.2f}' for v in runs)))
    out+=["","## 允许重排改变全部时刻，假设每个计算步有最短耗时","",
          "表头的 ms 为假设值。实测最短步是本批非抢占组中观察到的最小值，只作参照，不能保证其他调度也满足此下限。",""]
    out+=headers(["批次","立即验证实测全程","实测最短步ms","代入该步的上界",*(d+"ms" for d in doc["57"]["assumptions"])])
    for n,b in doc.items():
        out.append(row(n,"、".join(str(x["passed"]) for x in b["clocks"]["joint_fifo"]),
                   f'{b["floor"]:.2f}',b["floor_bound"]["upper"],*(v["upper"] for v in b["assumptions"].values())))
    return "\n".join(out)


if __name__=="__main__":
    root=Path(sys.argv[1])
    doc=report(root,int(sys.argv[2]))
    if sys.argv[3:]==["--table"]:
        assert doc==json.loads((root/"issue_capacity.json").read_text())
        print(table(doc))
    else:
        assert len(sys.argv)==3
        print(json.dumps(doc,indent=2))
