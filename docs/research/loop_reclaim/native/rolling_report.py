"""Paired outcomes from the n33 moving-window development and follow-up runs."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import sys

from suspend_prefix import CLOCKS,feasible
from window import ARMS,MODES

PAIRS=(("walk","first"),("walk24","joint_fifo"),("walk","joint_fifo"),
       ("walk",ARMS[0]),("guarded","walk"),("guarded","joint_fifo"))


def report(root,numbers,arms=ARMS,pairs=PAIRS):
    detail={}
    pairings=[]
    samples={k:[] for k in arms}
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        audit=json.loads((root/f"traffic{n}_audit.json").read_text())
        if n in (67,68):
            old=json.loads((root/f"traffic{n-6}.json").read_text())
            for k in ("cfg","inputs","base","reference","initial","arrivals","work","stops",
                      "pre_drop","ids","origins","committed_only","cohort","model","device"):
                assert d[k]==old[k],k
        assert d["repeats"]==2
        detail[n]={}
        for k in arms:
            group=audit["arms"][k]
            detail[n][k]=[len(v["passed"]) for v in group]
            for v in group:
                data=dict(v)
                data["tokens"]=sum(d["work"])
                data["committed"]=len(set(v["passed"])&set(d["committed_only"]))
                data["old"]=sum(j<8 for j in v["passed"])
                data["middle"]=sum(16<=j<40 for j in v["passed"])
                samples[k].append(data)
        for rep in range(2):
            for left,right in pairs:
                a,b=[audit["arms"][k][rep] for k in (left,right)]
                pa,pb=set(a["passed"]),set(b["passed"])
                second={int(j) for j,v in a["detail"].items() if v["early"]>=2}
                deeper={int(j) for j,v in a["detail"].items() if v["start"]!=3}
                pairings.append(dict(batch=n,rep=rep,left=left,right=right,
                    gained=sorted(pa-pb),lost=sorted(pb-pa),second=sorted(second),
                    deeper=sorted(deeper),direct=sorted((pa-pb)&second),direct_loss=sorted((pb-pa)&second)))
    summary={}
    for key,items in samples.items():
        seconds=sum(x["ms"] for x in items)/1000
        passed=sum(len(x["passed"]) for x in items)
        rates={x:sum(feasible(p,x) for v in items for p in v["pace"])/seconds for x in CLOCKS}
        assert abs(rates[100]-passed/seconds)<1e-8
        visits=[z for v in items for z in v["detail"].values()]
        starts=Counter(8*z["start"] for z in visits)
        used=Counter(8*k for z in visits for k in z["ran"])
        delivered=Counter(z["early"] for z in visits)
        count={k:sum(v[k] for v in items) for k in
               ("old","middle","committed","early","steps","reloads","tokens")}
        averages={k:mean(v[k] for v in items) for k in ("ms","host","device","old_finish","new_p95")}
        summary[key]=dict(**count,**averages,rate=passed/seconds,rates=rates,tps=count["tokens"]/seconds,
                          passed=passed,gaps=sum(len(x["gaps"]) for x in items),starts=starts,
                          used=used,delivered=delivered,max_tick=max(x["max_tick"] for x in items))
    contrasts={}
    for left,right in pairs:
        a,b=summary[left],summary[right]
        changes={k:100*(a[k]/b[k]-1) for k in ("rate","tps","host","old_finish","new_p95")}
        wins=[x for x in pairings if (x["left"],x["right"])==(left,right)]
        changes.update({k:sum(len(x[k]) for x in wins) for k in ("gained","lost","direct","direct_loss")})
        changes["budgets_won"]=sum(a["rates"][k]>b["rates"][k] for k in CLOCKS)
        contrasts[left+" vs "+right]=changes
    return dict(batches=detail,summary=summary,contrasts=contrasts,pairs=pairings)


def table(out,modes=MODES):
    print("# 相同硬件预算下的计时结果")
    print()
    print("每批每种方法计 96 次会话，含正反序。中间组每批 48 次，原有组 16 次，只保留已确认状态的新到组 20 次。")
    print()
    print("| 方法 | 前缀达标 | 原有 | 中间组 | 仅已确认 | 间隔达标 | 每秒前缀达标 | token/s | 每轮主机 GB | 每轮设备交接 GB | 原有完成 ms | 新到 P95 ms |")
    print("|---|"+"---:|"*11)
    for k,x in out["summary"].items():
        label="need" if k==ARMS[0] else k
        print(f'| {label} | {x["passed"]} | {x["old"]} | {x["middle"]} | {x["committed"]} | {x["gaps"]} | '
              f'{x["rate"]:.3f} | {x["tps"]:.1f} | {x["host"]/1e9:.2f} | {x["device"]/1e9:.2f} | '
              f'{x["old_finish"]:.0f} | {x["new_p95"]:.0f} |')
    print()
    print("| 轮换策略 | 起点 R0 / R8 / R16 / R24 | 各深度实际计算步 | 换段次数 | 确认 0 / 1 / 2 / 3 项的会话数 |")
    print("|---|---:|---:|---:|---:|")
    for k in modes:
        x=out["summary"][k]
        def counts(key,m):
            return " / ".join(str(x[key].get(m*h,0)) for h in range(4))
        print(f'| {k} | {counts("starts",8)} | {counts("used",8)} | {x["reloads"]} | {counts("delivered",1)} |')


if __name__=="__main__":
    out=report(Path(sys.argv[1]),range(67,int(sys.argv[2])+1))
    if "--table" in sys.argv:
        table(out)
    else:
        print(json.dumps(out,indent=2))
