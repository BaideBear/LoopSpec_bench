"""Pair requests by immutable input, separate last-step speed from real reuse time."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import sys

from pulse_policy import ARMS


def people(d,r):
    at=d["arrivals"]
    entry={j:0. for j in range(8)}
    waiting=set(range(8,len(at)))
    emitted=Counter()
    ends={}
    log=r["events"]
    for i,(now,entered,done,moves,rows,end,marked) in enumerate(log):
        for j in entered:
            waiting.remove(j)
            entry[j]=now
        queue=sum(at[j]<=now for j in waiting)
        for j,lane,p,k in rows:
            if not k or p[0]<3:
                continue
            emitted[j]+=1
            if emitted[j]<len(r["times"][j]):
                continue
            eligible=queue>0 and p==[3] and (j in marked or emitted[j]==32)
            assert end==r["times"][j][-1]
            reuse=None
            if eligible:
                # The admission decision following the graph must reuse
                # at least one opening. Simultaneous releases may share it.
                stamp,new,*_=log[i+1]
                assert new and stamp>=end
                reuse=stamp
            ends[j]=dict(start=now,duration=end-now,finish=end,candidate=eligible,reuse=reuse)
    assert len(ends)==len(at)==len(entry)
    out=[]
    for j,arrive in enumerate(at):
        times=r["times"][j]
        lag=entry[j]-arrive
        path=max(t-entry[j]-100*i for i,t in enumerate(times))
        hit=lag+path<=500
        assert hit==all(t<=arrive+500+100*i for i,t in enumerate(times))
        out.append(ends[j]|dict(user=j,lag=lag,path=path,hit=hit,expired=lag>=500))
    return out


def match(d,rows,other):
    common=[]
    shifts=[]
    for u,v in zip(rows["depth"],rows[other],strict=True):
        j=u["user"]
        assert j==v["user"]
        if u["candidate"] and v["candidate"]:
            delta={k:u[k]-v[k] for k in ("start","duration","finish","reuse")}
            assert abs(delta["start"]+delta["duration"]-delta["finish"])<1.e-6
            common.append(delta|dict(user=j))
        if j<8:
            assert not u["lag"] and not v["lag"]
        if u["hit"]==v["hit"]:
            continue
        gain=1 if u["hit"] else -1
        hit,miss=(u,v) if gain==1 else (v,u)
        # For a missed user, try substituting each of the two measured
        # terms alone. This is arithmetic, not a simulated policy.
        a=hit["lag"]+miss["path"]<=500
        b=miss["lag"]+hit["path"]<=500
        kind=("either" if b else "entry") if a else ("service" if b else "both")
        shifts.append(dict(user=j,gain=gain,kind=kind,expired=miss["expired"],
             delta_entry=u["lag"]-v["lag"],delta_service=u["path"]-v["path"]))
    return dict(batch=d["n"],rep=d["cfg"]["order"],other=other,common=common,shifts=shifts)


def collect(root,last):
    runs=[]
    people_log=[]
    for n in range(97,last+1):
        for o in (0,1):
            d=json.loads((root/f"pulse{n}_{o}.json").read_text())
            rows={r["schedule"]:people(d,r) for r in d["runs"]}
            people_log.append(dict(batch=n,rep=o,rows=rows))
            runs.extend(match(d,rows,a) for a in ARMS if a!="depth")
    result={}
    for label,ns in [("97",[97]),("98+99",[98,99])]:
        if max(ns)>last:
            continue
        g=result[label]={}
        for arm in ARMS:
            if arm=="depth":
                continue
            xs=[r for r in runs if r["batch"] in ns and r["other"]==arm]
            assert len(xs)==len(ns)*2
            paired=[v for r in xs for v in r["common"]]
            shifts=[v for r in xs for v in r["shifts"]]
            def causes(sign):
                subset=[z for z in shifts if z["gain"]==sign]
                c=Counter(z["kind"] for z in subset)
                return {k:c[k] for k in ("entry","service","either","both")}|dict(
                    count=len(subset),expired=sum(z["expired"] for z in subset))
            g[arm]=dict(n=len(paired),shorter=sum(z["duration"]<0 for z in paired),
                earlier=sum(z["reuse"]<0 for z in paired),
                **{k:mean(z[k] for z in paired) for k in ("start","duration","finish","reuse")},
                gain=causes(1),loss=causes(-1))
    return dict(summary=result,runs=runs,people=people_log)

def table(data):
    print("# 对同一请求，末步更快能否真的提前腾出槽位\n")
    print("只在两种运行的最后一步都能预测该请求即将结束且都有人等待时比较。"
          "时间是 depth 减去对应对照的均值，单位 ms。下一次准入指确认后的首次新准入决策。"
          "同一步结束多人时可能共享下一次准入。")
    for key,g in data["summary"].items():
        print(f"\n## {key}\n")
        print("| 对照 | 共同满足 | 末步更短 | 末步开始差 | 末步时长差 | 结束差 | 下次准入差 | 下次准入更早 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm,r in g.items():
            print(f'| {arm} | {r["n"]} | {r["shorter"]} | {r["start"]:+.2f} | {r["duration"]:+.2f} | '
                  f'{r["finish"]:+.2f} | {r["reuse"]:+.2f} | {r["earlier"]} |')
        print("\n每组四个数依次为仅换排队时间能追回、仅换入场后耗时能追回、换其中任意一项都行、两项都要换。"
              "只统计两种方法的达标状态发生变化的请求。只做代数替换。\n")
        print("| 对照 | 达标增加 | 增加分解 | 达标减少 | 减少分解 |")
        print("|---|---:|---|---:|---|")
        for arm,r in g.items():
            def fmt(c):
                cells=" / ".join(str(c[k]) for k in ("entry","service","either","both"))
                return f'{c["count"]} | {cells}'
            print(f'| {arm} | {fmt(r["gain"])} | {fmt(r["loss"])} |')


if __name__=="__main__":
    data=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,separators=(",",":")))
