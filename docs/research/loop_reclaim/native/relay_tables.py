"""Markdown report computed from audited relay traces on n33 CPU."""
import json
from pathlib import Path
import sys

from band_tables import headers,row,short
from relay_report import report


def build(root,last):
    summary=report(root,last)
    assert summary==json.loads((root/"relay_report.json").read_text())
    out=["# 多次交付和正式入场的配对实测","",
         "[方法和限制](relay.md) · [复算报告](relay_report.json) · [生成程序](relay_tables.py)","",
         "每批 24 份会话各运行两次，按正序和逆序测试。每秒达标为达到首项 500 ms 且后续任意间隔不超过 750 ms 的会话观测总数除以总秒数。"
         "主机传输为每轮显式上传与回传载荷之和，设备交接只计暂存区向完整槽的设备内复制，单位 GB。时间为 ms，"
         "原有完成指六条非保护流平均完成，保护流另报。新到 P95 完成先逐轮计算再平均。",""]
    out.extend(headers("批次 完整历史数 与此前历史重合 与此前题号重合".split()))
    for n,v in summary["overlap"].items():
        out.append(row(f"[{n}](traffic{n}.json) · [审计](traffic{n}_audit.json)",
                       v["histories"],v["history_overlap"],v["query_overlap"]))
    out.extend(["","历史按输入哈希与所有在先批次比较，题号独立比较。题号重复时，构造出的上下文仍可能不同。",""])
    for group,title in (("development","已知开发负载"),("new","新种子")):
        if group not in summary:
            continue
        d=summary[group]
        t=d["totals"]
        out.extend([f"## {title}","",f'共 {t["runs"]} 次运行，{t["outputs"]} 个计时内输出。',""])
        out.extend(headers("方案 各轮达标 每秒达标 主机传输 设备交接 平均完成 原有完成 保护流完成 新到首项 新到第二项 新到P95完成".split()))
        for name,v in d["arms"].items():
            out.append(row(short(name),"、".join(map(str,v["counts"])),f'{v["rate"]:.3f}',
                       *(f"{v[k]/1e9:.2f}" for k in ("host_bytes","d2d_bytes")),
                       *(round(v[k]) for k in ("avg","old_finish","hot_finish","new_first","new_second","new_p95"))))
        out.extend(["","下表为各轮计数之和。提前服务包括 need 借用或暂存区确认，挽回指上述请求在 order 下未达标、在本策略下达标。"
                    "轮换者指曾被下一位从暂存区换回主机的人。检查点组是每轮四条仅保留已确认状态的请求。",""])
        out.extend(headers("方案 提前服务 其中达标 其中挽回 第二项间隔超时 轮换者 轮换者达标 检查点组达标 R24达标 新到达标 首项超过1250ms 第二项超过1250ms".split()))
        for name,v in d["arms"].items():
            out.append(row(short(name),*(v[k] for k in ("visits","early_pass","first_saved","second_miss",
                          "rotations","resume_pass","committed_pass")),f'{v["deep_pass"]}/{v["deep"]}',
                          v["new_passed"],v["over1250"],v["beyond_1250_second"]))
        out.extend(["","相对右侧的百分比变化。得失按相同请求和计时轮次配对。胜平负为同一轨迹在 105 种时限下复算的结果，没有重新调度。",""])
        out.extend(headers("方案 每秒达标 主机传输 原有完成 新到第二项 新到P95完成 得/失 人数胜平负 速率胜平负".split()))
        for key,v in d["pairs"].items():
            def wtl(kind):
                return " / ".join(str(v["sensitivity"][kind].get(x,0)) for x in ("wins","ties","losses"))
            out.append(row(" 对 ".join(map(short,key.split(" vs "))),
                       *(f'{v["pct"][k]:+.2f}%' for k in ("rate","host_bytes","old_finish","new_second","new_p95")),
                       " / ".join(str(v["changes"].get(k,0)) for k in ("won","lost")),wtl("passed"),wtl("rate")))
        out.append("")
    return "\n".join(out).rstrip()


if __name__=="__main__":
    print(build(Path(sys.argv[1]),int(sys.argv[2])))
