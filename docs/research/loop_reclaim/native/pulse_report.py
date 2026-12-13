"""Paired whole-queue metrics and a decomposition of changes in elapsed time."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from eot_report import aggregate,compare
from pulse_policy import ARMS


def summary(rows):
    x=aggregate(rows)
    def window(key):
        xs=[v for r in rows for v in r[key]]
        return dict(n=len(xs),ms=mean(xs) if xs else None)
    x.update(**{k:window(k) for k in ("queue_steps","candidates","openings")},
             **{k:sum(r[k] for r in rows) for k in ("pauses","limited","rescued","released",
                         "expired","new_miss","cold_hits","groups","copies")},
             **{k:mean(r[k] for r in rows) for k in ("step_ms","root_ready_ms","paused_ms",
                         "dma_to_ready","blocked")},
             milestones={str(i):mean(r["admissions"][i-9] for r in rows)
                         for i in range(10,rows[0]["population"]+1,10)})
    return x


def contrast(a,b):
    res=compare(a,b)
    # Exact two-factor Shapley decomposition of busy time G * T.
    # The residual contains idle waits and bookkeeping outside graph steps.
    for y,x,r in zip(a,b,res["runs"],strict=True):
        ng,nf=x["graphs"],y["graphs"]
        t,u=x["step_ms"],y["step_ms"]
        cost=(nf-ng)*(t+u)/2
        step=(u-t)*(ng+nf)/2
        assert abs(cost+step-(nf*u-ng*t))<1.e-5
        r.update(more_graphs_ms=cost,step_change_ms=step,residual_ms=y["ms"]-x["ms"]-cost-step,
                 opening_ms=mean(y["openings"])-mean(x["openings"]),
                 root_ms=y["root_ready_ms"]-x["root_ready_ms"])
    for k in ("more_graphs_ms","step_change_ms","residual_ms","opening_ms","root_ms"):
        res[k]=mean(x[k] for x in res["runs"])
    return res


def stats(rows):
    g={a:[r for r in rows if r["arm"]==a] for a in ARMS}
    assert len({r["uploads"] for r in rows if r["batch"]==rows[0]["batch"]})==1
    return dict(summary={a:summary(g[a]) for a in ARMS},pairs={
        a:contrast(g["depth"],g[a]) for a in ARMS if a!="depth"})


def collect(root,last):
    rows=[]
    sources=[]
    for n in range(97,last+1):
        for o in (0,1):
            data=json.loads((root/f"pulse{n}_{o}_audit.json").read_text())
            assert data["sha256"]==sha256((root/data["file"]).read_bytes()).hexdigest()
            assert (data["n"],data["order"])==(n,o)
            rows.extend(data.pop("samples"))
            sources.append(data)
    groups={str(n):stats([r for r in rows if r["batch"]==n]) for n in range(97,last+1)}
    if last==99:
        groups["98+99"]=stats([r for r in rows if r["batch"]!=97])
    return dict(files=sources,total={k:sum(x[k] for x in sources) for k in ("copies","outputs","groups")},
                runs=len(rows),groups=groups,
                details=[{k:r[k] for k in ("batch","rep","arm","graphs","ms","expired","pauses","passed",
                         "first95","resident","step_ms","root_ready_ms","rescued")} for r in rows])

def table(report):
    t=report["total"]
    print("# 分组重建的配对复测\n")
    print(f'{report["runs"]} 轮，{t["outputs"]:,} 个确认输出，{t["copies"]:,} 笔传输，'
          f'{t["groups"]:,} 个单独记录的投影组。批次 97 用于调试。\n')
    print("每秒达标按总达标数除以总排空时间。P95 先在每条队列内取值再平均。"
          "候选步指有等待者且按真实深度存在本步有机会结束的请求。局部步的构成会随策略改变。"
          "入场均值从第十次入场开始，包含全部后续入场。时间单位均为 ms。")
    for key,d in report["groups"].items():
        print(f"\n## {key}\n")
        print("| 策略 | 全程达标 | 每秒达标 | token/s | 新到首项 P95 | 新到完成 P95 | 原有完成 | 入场均值 | 根就绪 | 入场前过期 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k,r in d["summary"].items():
            print(f'| {k} | {r["hits"]}/{r["count"]} | {r["rate"]:.3f} | {r["tps"]:.2f} | '
                  f'{r["first95"]:.1f} | {r["p95"]:.1f} | {r["resident"]:.1f} | '
                  f'{r["openings"]["ms"]:.1f} | {r["root_ready_ms"]:.2f} | {r["expired"]} |')
        print("\n| 策略 | 图数 | 平均图步 | 候选步 | 其中释放 | 候选步耗时 | 实际阻塞次数 | 每轮阻塞 | 放行组数 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k,r in d["summary"].items():
            c=r["candidates"]
            print(f'| {k} | {r["graphs"]} | {r["step_ms"]:.2f} | {c["n"]} | {r["released"]} | '
                  f'{c["ms"]:.2f} | {r["pauses"]} | {r["paused_ms"]:.1f} | {r["rescued"]} |')
        print("\n| depth 对 | 逐轮达标吞吐变化 % | 总变化 | 达标增 / 减 | 额外图数耗时 | 单步变化 | 其他 | 入场变化 |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for k,r in d["pairs"].items():
            rates=" / ".join(f'{p["rate"]:+.1f}' for p in r["runs"])
            print(f'| {k} | {rates} | {r["rate"]:+.2f}% | {r["gain"]} / {r["loss"]} | '
                  f'{r["more_graphs_ms"]:+.1f} | {r["step_change_ms"]:+.1f} | '
                  f'{r["residual_ms"]:+.1f} | {r["opening_ms"]:+.1f} |')
    print("\n时间分解按每对实测的图数差乘双方平均步长、步长差乘双方平均图数计算。"
          "两项之和等于图步总时间差，其他为排空时间差的剩余部分。仅为记账分解。")


if __name__=="__main__":
    d=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(d)
    else:
        print(json.dumps(d,indent=2))
