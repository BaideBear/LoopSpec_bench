"""Generate the readable comparison on the cluster after packet-level checks."""
from pathlib import Path
import json
import sys
from band_tables import headers,row,short
from joint_report import report


def build(root,last):
    ref=report(root,last)
    assert ref==json.loads((root/"joint_report.json").read_text())
    out=["# 完整槽重入与暂存区并行确认","",
         "[假设与方法](joint.md) · [逐请求变化](joint_report.json) · [逐事件检查与配对](joint_report.py)","",
         "按相同输入与计时轮次配对。每轮 24 条会话，正序和逆序各跑一次，时限为首项 500 ms、之后间隔最多 750 ms。"
         "主机传输与设备交接均是每轮 GB。原有完成只计六条非保护流。时间为 ms，新到 P95 完成时间先逐轮计算再平均。",""]
    for name,v in [*ref["cases"].items(),("合并",dict(arms=ref["pooled"]))]:
        if name=="合并" and len(ref["cases"])==1:
            continue
        if name=="合并":
            out.extend(["## 合并",""])
        else:
            out.extend([f'## [{name}]({name}.json) · [审计]({name}_audit.json)',"",
                        f'与第 {v["matched"]} 批的输入和 R32 参照相同，计时内输出 {v["outputs"]} 个。',""])
        out.extend(headers("策略 各轮达标 每秒达标 主机传输 设备交接 原有完成 保护流完成 新到第一项 新到第二项 新到P95完成".split()))
        for k,a in v["arms"].items():
            out.append(row(short(k),"、".join(map(str,a["counts"])),f'{a["rate"]:.3f}',
                           *(f"{a[j]/1e9:.2f}" for j in ("host_bytes","d2d_bytes")),
                           *(round(a[j]) for j in ("old_finish","hot_finish","new_first","new_second","new_p95"))))
        out.append("")
    out.extend(["## 同步发生的事件","",
        "同一步指普通槽内已发出恢复操作、同一调度步在暂存区完成一次 R32 确认。记录的是提交动作，"
        "没有从主机时钟推断设备流重叠比例。下表按所有计时轮次求和，提前服务包含 need 的借用。",""])
    out.extend(headers("策略 提前服务 其中达标 第二项间隔超时 轮换 同步步数 同步确认者达标 同步重入数 同步重入者达标 仅已确认状态达标".split()))
    for k,a in ref["pooled"].items():
        out.append(row(short(k),*(a["details"].get(z,0) for z in ("early","met","late12","rotated",
                        "joint","joint_met","parallel_returns","parallel_met","only_committed"))))
    out.extend(["","## 配对结果","",
                "相对右侧的变化率。时限敏感性只在固定轨迹上复算 105 个时限组合，不增加独立输入数。",""])
    out.extend(headers("比较 每秒达标 主机传输 原有完成 新到第二项 新到P95完成 得/失 每秒达标胜平负".split()))
    for key,v in ref["pairs"].items():
        out.append(row(" 对 ".join(map(short,key.split(" vs "))),
                       *(f'{v["pct"][k]:+.2f}%' for k in ("rate","host_bytes","old_finish","new_second","new_p95")),
                       " / ".join(str(v["changes"].get(z,0)) for z in ("won","lost")),
                       " / ".join(str(v["rate_grid"].get(z,0)) for z in ("wins","ties","losses"))))
    return "\n".join(out)


if __name__=="__main__":
    print(build(Path(sys.argv[1]),int(sys.argv[2])))
