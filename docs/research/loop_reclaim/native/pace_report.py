"""Rate controls across paired EOS runs. Do not count repeated histories as extra users."""
from pathlib import Path
import json
from statistics import mean
import sys
from eot_report import aggregate,compare

MODES=("nine","last","seal","free")
CAPS=(0,32,20)


def collect(root,last):
    assert last in (95,96)
    data={}
    for n in range(95,last+1):
        a=json.loads((root/f"pace{n}_audit.json").read_text())
        assert a["n"]==n and a["runs"]==24 and len(a["lengths"])==48
        for position,x in enumerate(a["samples"],1):
            x.update(population=len(a["lengths"]),tokens=sum(a["lengths"]),position=position,
                     horizon_ms=2500,batch=n)
        data[n]=a
    def group(cap):
        arms={m:[x for a in data.values() for x in a["samples"] if x["cap"]==cap and x["arm"]==m]
              for m in MODES}
        def desc(xs):
            z=aggregate(xs)
            z.update(blocked=mean(x["blocked"] for x in xs),copies=sum(x["copies"] for x in xs),
                wait=mean(x["queue_mean_ms"] for x in xs),lag=mean(x["lag_mean_ms"] for x in xs),
                max_lag=max(x["lag_max_ms"] for x in xs),max_queue=max(x["queue_max_ms"] for x in xs),
                **{k:sum(x["volume"] for x in xs)/sum(x[clock] for x in xs)/1e6 for k,clock in
                   [("drain","ms"),("span","span_ms"),("active","dma_ms")]})
            return z
        return dict(summary={m:desc(xs) for m,xs in arms.items()},
            paired={a+" vs "+b:compare(arms[a],arms[b]) for a,b in
                    (("seal","free"),("seal","last"),("seal","nine"),("last","nine"),("free","nine"))},
            batches={n:{m:desc([x for x in xs if x["batch"]==n]) for m,xs in arms.items()} for n in data})
    rounds=[{k:x[k] for k in ("batch","position","rep","arm","cap","ms","high","reloads","copies",
             "volume","lag_max_ms","blocked","long")}|dict(hits=len(x["passed"]))
            for a in data.values() for x in a["samples"]]
    return dict(conditions={c:group(c) for c in CAPS},runs=len(rounds),
        outputs=sum(a["outputs"] for a in data.values()),copies=sum(x["copies"] for x in rounds),
        histories=sum(len(a["lengths"]) for a in data.values()),rounds=rounds)


def show(d):
    print("# 调整主机提交速率后的真实模型计时\n")
    print(f'{d["histories"]} 条复用历史，{d["runs"]} 轮，核对 {d["outputs"]} 项输出、{d["copies"]} 笔传输。')
    for cap,g in d["conditions"].items():
        print("\n## "+(f"{cap} GB/s" if cap else "不限速")+"\n")
        print("| 方案 | 达标 | 每秒达标 | 每秒生成 | 新到首项 P95 ms | 新到完成 P95 ms | 原有完成 ms | 每轮上传 GB | 总重载 |")
        print("|---|"+"---:|"*8)
        for m,x in g["summary"].items():
            print(f'| {m} | {x["hits"]}/{x["count"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | '
                  f'{x["first95"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | '
                  f'{x["uploads"]/1e9:.2f} | {x["reloads"]} |')
        print("\n| 配对 | 每秒达标变化 | 各轮 | 上传 | 首项 P95 | 完成 P95 | 原有完成 | 逐人增 / 减 |")
        print("|---|"+"---:|"*7)
        for name,x in g["paired"].items():
            seq=" / ".join(f'{r["rate"]:+.1f}%'+("*" if r["long"] else "") for r in x["runs"])
            print(f'| {name} | {x["rate"]:+.2f}% | {seq} | {x["uploads"]:+.2f}% | {x["first95"]:+.2f}% | '
                  f'{x["p95"]:+.2f}% | {x["resident"]:+.2f}% | {x["gain"]} / {x["loss"]} |')
        print("\n| 方案 | 全期 GB/s | 首笔至末笔 GB/s | 操作期间 GB/s | 平均排队 ms | 平均提交滞后 ms | 最长滞后 ms | 无行等待 ms/轮 |")
        print("|---|"+"---:|"*7)
        for m,x in g["summary"].items():
            print(f'| {m} | {x["drain"]:.2f} | {x["span"]:.2f} | {x["active"]:.2f} | {x["wait"]:.2f} | '
                  f'{x["lag"]:.3f} | {x["max_lag"]:.2f} | {x["blocked"]:.2f} |')
    print("\n## 原始次序\n")
    print("| 批次 | 位置 | 方案 | 限额 GB/s | 达标 | 排空 ms | 上传 GB | 重载 | 最长图步 ms |")
    print("|---:|---:|---|"+"---:|"*6)
    for r in d["rounds"]:
        print(f'| {r["batch"]} | {r["position"]} | {r["arm"]} | {r["cap"] or "无"} | '
              f'{r["hits"]} | {r["ms"]:.1f} | {r["volume"]/1e9:.2f} | {r["reloads"]} | {r["high"]:.1f} |')


if __name__=="__main__":
    d=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(d)
    else:
        print(json.dumps(d,indent=2))
