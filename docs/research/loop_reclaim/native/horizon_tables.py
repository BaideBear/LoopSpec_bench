"""Render audited metrics from the long-queue study; no new clocks."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys

from horizon_report import ARMS,PRIMARY

NAMES=dict(zip(ARMS,("drain","pledge","order","immediate","完整搬运 pledge","reserve","完整搬运 wholecost"),strict=True))
ORDER="sany+order@3/path"


def render(root,n):
    h,c,f=[json.loads((root/file).read_text()) for file in
           ("horizon_report.json","coverage_changes.json","admission_forecast.json")]
    assert list(h["cases"])[-1]==list(c["cases"])[-1]==list(f["inputs"])[-1]==f"traffic{n}"
    def metrics(arms):
        print("| 方法 | 达标总数 | 每秒达标 | 中间组每秒达标 | 原有达标 | 借用 | 新到首项 | 新到第二项 | 新到完成 | 新到 P95 完成 | 双向 GB |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k in ARMS:
            v=arms[k]
            count=sum(v["passed_counts"])
            old=v["old_passed"]+v["hot_passed"]
            assert count==round((old+v["new_passed"])*len(v["passed_counts"]))
            print(f'| {NAMES[k]} | {count} | {v["passed_per_s"]:.2f} | {v["middle_passed_per_s"]:.2f} | {old:g} | {v["visits"]:g} | {v["new_first"]:.0f} | {v["new_second"]:.0f} | {v["new_finish"]:.0f} | {v["new_p95"]:.0f} | {v["wire"]:.2f} |')
        print()
    print("# 按到达速率和种子复算全部结果\n")
    print("[实验设置和解释](horizon.md) · [逐次审计](coverage_changes.md) · [不借用时的预测](admission_forecast.md) · [制表代码](horizon_tables.py)\n")
    print("每批 48 条，正逆序各一次。达标总数和得失按请求观测累加，每秒达标用全组实际排空时间作分母，中间组用到达区间长度作分母。原有达标和借用按每次运行取平均，分别以 8 和 40 为上限。时间单位为 ms，P95 先逐轮计算再取均值。合并两批的分母为 192 个观测，单批为 96 个。\n")
    for ms,arms in h["pooled"].items():
        keys=[k for k,v in h["cases"].items() if str(v["horizon_ms"])==ms]
        print(f'## 每秒 {40000/int(ms):g} 条，{len(keys)} 批\n')
        metrics(arms)
        print("| pledge 相对谁 | 每秒达标 | 中间组每秒达标 | 原有可抢占组完成 | 新到 P95 完成 | 传输 | 借用组得 / 失 | 其他新到得 / 失 | 原有得 / 失 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k in ARMS:
            if k==PRIMARY:
                continue
            v=arms[k]
            def delta(field):
                return f"{100*(arms[PRIMARY][field]/v[field]-1):+.2f}%" if v[field] else "无分母"
            p=c["pooled"]["ms_"+ms][k]
            assert p["primary"]==sum(arms[PRIMARY]["passed_counts"]) and p["control"]==sum(v["passed_counts"])
            def change(group):
                return f'{p[group+"_gain"]} / {p[group+"_loss"]}'
            vals=[NAMES[k],*[delta(x) for x in ("passed_per_s","middle_passed_per_s","old_finish","new_p95","wire")],
                  *[change(x) for x in ("guest","other","old")]]
            print("| "+" | ".join(vals)+" |")
        print()
        p=c["pooled"]["ms_"+ms][ORDER]
        print(f'对照 order 在 {p["new_r24"]} 个 R24 新到观测中有 {p["missed_r24"]} 个超时。pledge 实际借用 {p["guests"]} 次，其中 {p["guest_passed"]} 次全程达标。两种方法到首项等待超过 1250 ms 的新请求分别有 {p["control_past_1250"]} 和 {p["new_past_1250"]} 个。\n')
        print("| order 实测决策点 | 正确报超时 | 误报超时 | 漏报超时 | 正确报按时 |")
        print("|---|---:|---:|---:|---:|")
        for group,rows in f["pooled"]["ms_"+ms].items():
            for mode,z in rows.items():
                label="全部" if group=="all" else "无人等待过长"
                print(f'| {label}，{mode} | {z["tp"]} | {z["fp"]} | {z["fn"]} | {z["tn"]} |')
        print()
        for key in keys:
            s=h["cases"][key]
            print(f'### 第 {key[7:]} 批，种子 {s["seed"]}\n')
            print(f'[原始记录]({key}.json) · [审计]({key}_audit.json)。{s["runs"]} 次运行，{s["outputs"]} 个计时内输出，{s["swaps"]} 次交接。\n')
            metrics(s["arms"])


if __name__=="__main__":
    with redirect_stdout(StringIO()) as stream:
        render(Path(sys.argv[1]),int(sys.argv[2]))
    print(stream.getvalue().rstrip())
