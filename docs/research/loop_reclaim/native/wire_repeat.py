"""Apply the development bounds to all original paired traces without changing the inputs."""
import json
from pathlib import Path
import sys

import gate_envelope
import gate_clock
import gate_value
import wire_limit
import wire_demand


def analyze(root,n,o):
    tag=f"wire{n}_{o}"
    raw=json.loads((root/f"{tag}.json").read_text())
    a=json.loads((root/f"{tag}_audit.json").read_text())
    limits=wire_limit.analyze(root,f"{n}_{o}")
    demand=wire_demand.analyze(root,n,o)
    clock=gate_clock.report(root,tag)
    values=gate_value.analyze(root,tag)
    graph=gate_envelope.report(root,tag)
    assert limits["sha256"]==demand["digest"]==clock["sha256"]==values["sha256"]==graph["sha256"]==a["sha256"]
    arms={}
    for m in ("kv","exp","delta"):
        x,=[r for r in a["samples"] if r["cap"]==20 and r["arm"]==m]
        v,=[u["summary"] for u in values["values"] if u["rate"]==20 and u["mode"]==m]
        g,=[u["tests"] for u in clock["values"] if u["rate"]==20 and u["mode"]==m]
        l=limits["methods"][m]
        w,=[s for s in l["scores"] if (s["first"],s["inc"])==(500,100)]
        assert x["cold_hits"]==w["hits"]==len(g["prefix"]["observed_hits"])
        arms[m]=dict(actual=x["cold_hits"],ceiling=w["upper"],witness=w["witness"],
                match=l["calendar"],activity=v,
                loss={k:[(z["user"],z["position"],z["actual"],z["deadline"],z["earliest"])
                        for z in t["lost_from_hits"]] for k,t in g.items()},
                arrivals=x["order"],passed=x["passed"],first95=x["first95"],graphs=x["graphs"])
    size={m:graph["sets"][m] for m in ("-1","0","8","12","15")}
    return dict(tag=tag,sha256=a["sha256"],arms=arms,conditional=size,check=graph["coverage"],
                transfer={m:demand["controls"][m] for m in size},population=len(raw["ids"]))


def table(data):
    print("# 跨队列复核早期传输与投机后继的判断\n")
    print("沿用每轮实测的 20 GB/s 条件。每个队列的 16 位新用户重复两次。")
    print("人数上界只约束交易、到达及期限，不限制图步。最后两列固定当次真实图步、准入与可见就绪时刻。")
    print("新增失约为放宽计算后仍无法保住的原达标请求，真实重跑会改变日历。\n")
    print("| 队列与次序 | 格式 | 实测达标 | 人数上界 | 未齐后继行 | 确认保留 | 仅推根追不上原时刻的输出 | 全等齐新增失约 | 仅推根新增失约 |")
    print("|---|---|"+"---:|"*7)
    for item in data:
        for m,r in item["arms"].items():
            v=r["activity"]
            print(f'| {item["tag"]} | {m} | {r["actual"]} | {r["ceiling"]} | {v["partial_draft"]} | '
                  f'{v["useful"]} | {v["root"]["late"]} | {len(r["loss"]["full"])} | {len(r["loss"]["root"])} |')
    print("\n## 指数 KV 追平差分 KV 的必要速率\n")
    print("单位 GB/s。免除私有传输。逐项列只约束交付时间。固定图步列额外限定非空图的结束时刻，")
    print("允许重新选择所有段的首次读取与排队次序。首读列另用真实首次使用图的结束时间限制最晚发起。\n")
    print("| 队列与次序 | 逐项交付 | 固定图步 | 允许多一图 | 固定首读 | 固定图步可排除延迟 ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for item in data:
        u=item["conditional"]["0"]
        delay="—" if u["delay"] is None else f'{u["delay"]["excluded_ms"]:.1f}'
        print(f'| {item["tag"]} | {item["arms"]["exp"]["match"]["bands"]["gbs"]:.3f} | '
              f'{u["match"]["window"]["gbs"]:.3f} | {u["one_more"]["window"]["gbs"]:.3f} | '
              f'{item["transfer"]["0"]["band_only"]["gbs"]:.3f} | {delay} |')


if __name__=="__main__":
    data=[analyze(Path(sys.argv[1]),n,o) for n in (101,102) for o in (0,1)]
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
