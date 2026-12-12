"""Report measured schedule effects and distinguish early output from admission."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from band import BASE
from band_report import report
from continuation_report import metric


def headers(columns):
    return ["| "+" | ".join(columns)+" |","|:--|"+"---:|"*(len(columns)-1)]


def row(*items):
    return "| "+" | ".join(map(str,items))+" |"


def short(k):
    return {BASE[0]:"order",BASE[1]:"need"}.get(k,k)


def diagnose(d):
    outcomes=defaultdict(list)
    for r in d["runs"]:
        mode=r["arm"]
        if mode in BASE or mode=="reserve":
            continue
        ready={j:ms for j,_,ms in r["prefetch"]}
        enter={}
        for now,changes,_,_,_,_,end in r["events"]:
            for i,j,action in changes:
                if action=="promote":
                    enter[j]=now
        assert ready.keys()==enter.keys()
        before=0
        for j,at in ready.items():
            times=r["times"][j]
            early=times[0]<=enter[j]
            # The measured time at CPU publication precedes the next
            # scheduling decision, including a same-clock handoff.
            m=metric(times,d["arrivals"][j])
            if early:
                before+=1
            reference=next(v for v in d["runs"] if v["rep"]==r["rep"] and v["arm"]==BASE[0])
            p=metric(reference["times"][j],d["arrivals"][j])
            outcomes[mode].append((early,enter[j]-at,enter[j]-times[0],
                                   m["late_first"],m["late12"],m["passed"],p["passed"]))
        assert before==r["stats"].get("early",0)
    return outcomes


def build(root,last):
    summary=report(root,last)
    assert summary==json.loads((root/"band_report.json").read_text())
    out=["# 末段暂存与提前确认的实测对照","",
         "[算法与复现](band.md) · [逐请求配对](band_report.json) · [复算程序](band_tables.py)","",
         "所有组分配相同暂存空间。每批 24 份会话，正逆序各一次。每秒达标为达标总数除以各轮排空总秒数。"
         "首项限 500 ms，后续每次停顿限 750 ms。传输为每轮 GB，D2D 只计从暂存区交接时的设备内复制。"
         "原有完成单列 6 条非保护流。新到 P95 先逐轮计算再取平均。时间单位均为 ms。",""]
    fields="方案 各轮达标 每秒达标 主机传输 D2D 平均完成 原有完成 保护流完成 新到首项 新到第二项 新到P95完成".split()
    outcomes=defaultdict(list)
    for case,v in [*summary["cases"].items(),("合并",dict(arms=summary["pooled"]))]:
        if case!="合并":
            d=json.loads((root/(case+".json")).read_text())
            for k,items in diagnose(d).items():
                outcomes[k].extend(items)
            out.extend([f'## [{case}]({case}.json) · [核验]({case}_audit.json)',"",
              f'与第 {v["matched"]} 批使用相同输入。新增张量 {v["extra_bytes"]:,} 字节。'
              f'相对之前运行的活跃分配差 {v["change_live_bytes"]:,} 字节。本次 PyTorch 分配峰值 {v["peak"]:,} 字节。',""])
        elif len(summary["cases"])==1:
            continue
        else:
            out.extend(["## 合并",""])
        out.extend(headers(fields))
        for k,a in v["arms"].items():
            out.append(row(short(k),"、".join(map(str,a["counts"])),f'{a["rate"]:.3f}',
                       *(f"{a[j]/1e9:.2f}" for j in ("host_bytes","d2d_bytes")),
                       *(round(a[j]) for j in ("avg","old_finish","hot_finish","new_first","new_second","new_p95"))))
        out.append("")
    out.extend(["## 从暂存到正式驻留","",
        "预取次数、提前确认次数与推迟叶子次数按所有运行求和。就绪余量指正式接纳决策时间减去末段复制完成时间，"
        "使用 CPU 与设备相对时钟。负值表示作出决策时数据仍在途中。提前量指正式接纳决策时间减去首项交付时刻。"
        "后三列只统计提前交付的观测。order 是同一批、轮次、请求的对应表现。",""])
    out.extend(headers("方案 预取 提前确认 推迟叶子 平均就绪余量 平均提前量 第二项间隔超时 全程达标 order达标".split()))
    for k,items in outcomes.items():
        a=summary["pooled"][k]
        actual=[x for x in items if x[0]]
        assert a["staged"]==len(items) and a["advanced"]==len(actual)
        def avg(arr,i):
            return round(mean(t[i] for t in arr)) if arr else "—"
        out.append(row(k,len(items),len(actual),a["deferred"],avg(items,1),avg(actual,2),
                       *(sum(x[i] for x in actual) for i in (4,5,6))))
    out.extend(["","## 相同请求的得失","",
        "百分比均相对于右侧方法。得失按实际提前确认的一组和其他人分开，分组由左侧实际运行决定。"
        "胜平负复用固定轨迹，枚举首项 400–600 ms 与后续间隔 500–1000 ms 的 105 个时限组合，不能视为独立实验。",""])
    out.extend(headers("左侧相对右侧 每秒达标 平均完成 原有完成 新到P95完成 提前组得失 其他人得失 人数胜平负 速率胜平负".split()))
    for label,item in summary["pairs"].items():
        c=item["changes"]
        def wl(part):
            return " / ".join(str(c.get("advanced_"+k,0) if part else c.get(k,0)-c.get("advanced_"+k,0))
                              for k in ("won","lost"))
        def wtl(name):
            return " / ".join(str(item["sensitivity"][name].get(k,0)) for k in ("wins","ties","losses"))
        out.append(row(" 对 ".join(map(short,label.split(" vs "))),
                       *(f'{item["pct"][z]:+.2f}%' for z in ("rate","avg","old_finish","new_p95")),
                       wl(True),wl(False),wtl("passed"),wtl("rate")))
    return "\n".join(out)


if __name__=="__main__":
    print(build(Path(sys.argv[1]),int(sys.argv[2])))
