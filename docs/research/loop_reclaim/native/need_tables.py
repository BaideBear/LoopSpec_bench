"""Pair the same request IDs across schedules and render the development study."""
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
import json
import sys

from need_report import ARMS, PRIMARY
from need_grid import build

TITLES={"length_1536":"1536 个历史位置，短队列","length_1024":"1024 个历史位置，短队列",
        "ms_5000":"1024 个历史位置，每秒 8 条","ms_4000":"1024 个历史位置，每秒 10 条"}
TAGS=dict(zip(ARMS,("order","need","pledge","solo","needone","完整搬运 need","完整搬运 needfull"),strict=True))


def table(head,rows):
    print("| "+" | ".join(head)+" |")
    print("|---|"+"---:|"*(len(head)-1))
    for row in rows:
        assert len(row)==len(head)
        print("| "+" | ".join(map(str,row))+" |")
    print()


def grouped(name,arms,counts,grid):
    base=arms[PRIMARY]
    print("## "+TITLES[name]+"\n")
    values=[]
    details=[]
    for arm in ARMS:
        v=arms[arm]
        item=[TAGS[arm],"、".join(map(str,v["passed_counts"])),f'{v["passed_per_s"]:.3f}']
        if "middle_per_s" in v:
            item.append(f'{v["middle_per_s"]:.3f}')
        item.extend([f'{v["visits"]:g}',f'{v["wire"]:.2f}'])
        item.extend(f"{v[k]:.0f}" for k in ("avg","old_finish","new_first","new_second","new_p95"))
        values.append(item)
        if arm==PRIMARY:
            continue
        q=counts[arm]
        assert q["primary"]==sum(base["passed_counts"])
        assert q["control"]==sum(v["passed_counts"])
        n=grid[arm]
        def change(group):
            return f'{q[group+"_gain"]} / {q[group+"_loss"]}'
        def delta(field):
            return f"{100*(base[field]/v[field]-1):+.2f}%" if v[field] else "无分母"
        def triples(key):
            return " / ".join(str(n[key].get(k,0)) for k in ("win","tie","loss"))
        details.append([TAGS[arm],delta("passed_per_s"),delta("wire"),delta("old_finish"),delta("new_p95"),
                        change("guest"),change("other"),change("old"),triples("coverage"),triples("rate")])
    mid=["中间组每秒达标"] if "middle_per_s" in base else []
    table(["方案","按轮达标","每秒达标",*mid,"借用","传输","平均完成","原有完成","新到首项","新到第二项","新到 P95 完成"],values)
    table(["need 对照","每秒达标","传输","原有完成","新到 P95 完成","借用组得失","其他新到得失","原有得失","达标数胜平负","达标速率胜平负"],details)
    v=counts[ARMS[0]]
    print(f'order 下新到 R24 请求有 {v["missed_r24"]}/{v["new_r24"]} 未达标。need 借用 {v["guests"]} 次，其中 {v["guest_passed"]} 次全程达标。'
          f'从到达到首项超过 1250 ms 的新用户观测从 {v["control_past_1250"]} 变为 {v["new_past_1250"]}。'
          f'两侧都距离时限超过 25 ms 的观测中，有 {v["clear_gain"]} 次挽回和 {v["clear_loss"]} 次损失。\n')


def render(root,last):
    d=json.loads((root/"need_report.json").read_text())
    grid=build(root,last)
    assert grid==json.loads((root/"need_grid.json").read_text())
    print("# 仅在正常排队可能迟到时启用末段恢复\n")
    print("[实验原理和限制](need.md) · [逐请求得失](need_report.json) · [时限敏感性](need_grid.json) · [生成代码](need_tables.py)\n")
    print("复用开发输入，固定首项 500 ms、随后每次间隔 750 ms。每批正逆序各一次。时间为 ms，传输为每轮双向 GB，借用按每轮平均次数统计。"
          "全组每秒达标用达标总数除以合计排空时间。中间组统计第 9 到第 32 条新到请求，分母为第 8 至 32 条到达的总时长。"
          "原有完成只统计可抢占的六条，原有得失包含两条保护流。新到 P95 完成时间先逐轮计算再平均。\n")
    print("得失按相同请求和计时轮次配对。借用组按 need 的实际选择分组，不能从分组推断一次动作的因果效果。"
          "各对照的胜平负仅在固定轨迹上复算 105 组时限，未重新调度。重复输入、同一输入的变速和各组时限均不增加独立输入数。\n")
    for key,arms in d["pooled"].items():
        grouped(key,arms,d["comparisons"][key],grid["pooled"][key])
    print("## 原始记录\n")
    rows=[]
    for key,v in d["cases"].items():
        rows.append([f"[{key}]({key}.json) · [审计]({key}_audit.json)",v["matched"],v["runs"],v["outputs"],v["swaps"],
                     *[f'{v["arms"][arm]["passed_per_s"]:.3f}' for arm in ARMS]])
    table(["批次","匹配批次","运行数","输出数","交接数",*TAGS.values()],rows)


if __name__=="__main__":
    with redirect_stdout(StringIO()) as out:
        render(Path(sys.argv[1]),int(sys.argv[2]))
    print(out.getvalue().rstrip())
