"""Paired nine-slot experiments. Group repeats by queue, not as new requests."""
from pathlib import Path
import json
from statistics import mean,median
import sys

from eot_report import aggregate,compare
from weave_policy import MODES

PAIRS=(("retry","shuffle"),("early","late"),("retry","early"),("retry","low"),
       ("retry","high"),("retry","stripe"),("retry","all"),("retry","kv"),
       ("all","kv"),("early","all"),("early","kv"))


def summary(rows):
    def by_kind(k):
        vals=[v for x in rows for v in x[k]]
        return dict(count=len(vals),mean=mean(vals) if vals else None)
    z=aggregate(rows)
    z.update(cold_hits=sum(x["cold_hits"] for x in rows),warm_hits=sum(x["warm_hits"] for x in rows),
        **{k:mean(x[k] for x in rows) for k in ("step_ms","root_ready_ms","save_ms","k_ms","h_ms",
                                               "rebuilds","queue_mean_ms","lag_mean_ms")},
        peak=max(x["peak"] for x in rows),overlap=by_kind("overlap_ms"),rest=by_kind("other_ms"))
    return z


def matched(g):
    def pair(l,r):
        left=g[l]
        right=g[r]
        res=compare(left,right)
        res.update(ms=100*(mean(x["ms"] for x in left)/mean(x["ms"] for x in right)-1),
                   root=100*(mean(x["root_ready_ms"] for x in left)/mean(x["root_ready_ms"] for x in right)-1))
        return res
    return dict(summary={m:summary(g[m]) for m in MODES},
        pairs={l+" vs "+r:pair(l,r) for l,r in PAIRS})


def collect(root,last):
    result=dict(histories=0,outputs=0,runs=0,bit_checked=0,copies=0,batches={},rounds=[],groups={})
    groups={}
    for n in range(97,last+1):
        d=json.loads((root/f"weave{n}.json").read_text())
        a=json.loads((root/f"weave{n}_audit.json").read_text())
        assert d["n"]==a["n"]==n
        cfg=d["cfg"]
        result["histories"]+=cfg["n"]
        for k in ("outputs","runs","bit_checked","copies"):
            result[k]+=a[k]
        result["batches"][n]=dict(tokens=sum(a["lengths"]),early=sum(x<32 for x in a["lengths"]),
            initial=cfg["n"],setup_peak=d["setup_peak"],host_prefix=d["allocation"]["host_prefix"],
            host_hidden=d["host_activations"],capture_ms=sum(x["prefill_capture_ms"] for x in d["checkpoint"]),
            match_retry_shuffle=sum(l==r for l,r in zip(
                next(r["masks"] for r in d["runs"] if r["policy"]=="retry")[8:],
                next(r["masks"] for r in d["runs"] if r["policy"]=="shuffle")[8:],strict=True)))
        for pos,x in enumerate(a["samples"],1):
            x.update(batch=n,tokens=sum(a["lengths"]),horizon_ms=cfg["horizon_ms"],population=cfg["n"])
            key=("dev" if n==97 else "held")+str(x["cap"])
            groups.setdefault(key,{m:[] for m in MODES})[x["arm"]].append(x)
            result["rounds"].append({k:x[k] for k in ("arm","batch","rep","ms","root_ready_ms","cap",
                "step_ms","long","high","graphs","uploads","cold_hits","warm_hits","rebuilds","save_ms")}
                |dict(order=pos,hits=len(x["passed"])))
    for key,g in groups.items():
        assert all(len(v)==(2 if key.startswith("dev") else 2*(last-97)) for v in g.values())
        result["groups"][key]=matched(g)
        result["groups"][key]["batches"]={n:{m:summary([x for x in xs if x["batch"]==n])
            for m,xs in g.items()} for n in sorted(set(x["batch"] for x in g["kv"]))}
    return result


def table(d):
    print("# 同一循环历史以不同表示恢复时的真实服务结果\n")
    print(f'{d["histories"]} 份历史，{d["runs"]} 轮，{d["outputs"]} 个输出，{d["copies"]} 次恢复操作。'
          f'离线逐位核对 {d["bit_checked"]:,} 个 BF16 元素。')
    for tag,g in d["groups"].items():
        title={"dev0":"开发，不限速","dev20":"开发，20 GB/s","held20":"验证，20 GB/s"}[tag]
        print("\n## "+title+"\n")
        print("| 方案 | 达标 | 其中新到 | 每秒达标 | 每秒生成 | 新到首项 P95 ms | 完成 P95 ms | 原有完成 ms | 上传 GB/轮 |")
        print("|---|"+"---:|"*8)
        for k,z in g["summary"].items():
            print(f'| {k} | {z["hits"]}/{z["count"]} | {z["cold_hits"]} | {z["rate"]:.3f} | {z["tps"]:.2f} | '
                  f'{z["first95"]:.1f} | {z["p95"]:.1f} | {z["resident"]:.1f} | {z["uploads"]/1e9:.3f} |')
        print("\n| 方案 | 每轮重建 | 保存 ms | 图步 ms | 根段就绪 ms | 重建操作 ms | 直传操作 ms | 峰值 GB |")
        print("|---|"+"---:|"*7)
        for m,z in g["summary"].items():
            print(f'| {m} | {z["rebuilds"]:.0f} | {z["save_ms"]:.1f} | {z["step_ms"]:.2f} | '
                  f'{z["root_ready_ms"]:.1f} | {z["h_ms"]:.1f} | {z["k_ms"]:.1f} | {z["peak"]/1e9:.3f} |')
        print("\n| 配对 | 每秒达标 | 各轮 | 排空 | 首项 P95 | 完成 P95 | 原有完成 | 达标增 / 减 |")
        print("|---|"+"---:|"*7)
        for name,x in g["pairs"].items():
            seq=" / ".join(f'{r["rate"]:+.1f}%'+("*" if r["long"] else "") for r in x["runs"])
            print(f'| {name} | {x["rate"]:+.2f}% | {seq} | {x["ms"]:+.2f}% | {x["first95"]:+.2f}% | '
                  f'{x["p95"]:+.2f}% | {x["resident"]:+.2f}% | {x["gain"]} / {x["loss"]} |')
    print("\n## 全部计时\n")
    print("| 批次 | 次序 | 限额 | 方法 | 达标 | 排空 ms | 图步数 | 均值 ms | 最长 ms |")
    print("|---:|---:|---:|---|"+"---:|"*5)
    for x in d["rounds"]:
        print(f'| {x["batch"]} | {x["order"]} | {x["cap"] or "无"} | {x["arm"]} | {x["hits"]} | '
              f'{x["ms"]:.1f} | {x["graphs"]} | {x["step_ms"]:.2f} | {x["high"]:.1f} |')


if __name__=="__main__":
    d=collect(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(d)
    else:
        print(json.dumps(d,indent=2))
