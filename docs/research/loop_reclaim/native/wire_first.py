"""Preserve the first completed live queue as a separate, exploratory result."""
from pathlib import Path
import json
import sys
from eot_inputs import STOP,digest
from wire_live_report import groups
from wire_policy import ARMS


def report(root):
    source=root/"wire101_0.json"
    d=json.loads(source.read_text())
    audit=json.loads((root/"wire101_0_audit.json").read_text())
    assert (101,0,digest(source))==(audit["n"],audit["order"],audit["sha256"])
    out=dict(sha256=audit["sha256"],runs=len(d["runs"]),outputs=audit["outputs"],copies=audit["copies"],
             stops=sum(t[-1] in STOP for t in d["reference"]),rates={})
    for rate in (0,20):
        samples=[s for s in audit["samples"] if s["cap"]==rate]
        g=groups(samples)
        levels=[]
        for first in (300,500,750,1000):
            for inc in (75,100,150):
                counts={}
                for r,s in zip(d["runs"],audit["samples"],strict=True):
                    assert (r["policy"],r["rate"])==(s["arm"],s["cap"])
                    if r["rate"]!=rate:
                        continue
                    hits=[i for i,(a,ts) in enumerate(zip(d["arrivals"],r["times"],strict=True))
                          if all(t<=a+first+k*inc for k,t in enumerate(ts))]
                    if (first,inc)==(500,100):
                        assert hits==s["passed"]
                    counts[s["arm"]]=dict(hits=len(hits),rate=len(hits)*1000/r["ms"])
                assert set(counts)==set(ARMS)
                levels.append(dict(first=first,inc=inc,counts=counts))
        wins={}
        for a in ARMS:
            wins[a]=sum(t["counts"]["delta"]["rate"]>t["counts"][a]["rate"] for t in levels)
        out["rates"][rate]=g|dict(levels=levels,wins=wins)
    return out


def table(d):
    print("# 第 101 批正序首测，单次结果\n")
    print(f'{d["runs"]} 轮，{d["outputs"]:,} 个确认输出，{d["copies"]:,} 笔传输。'
          f'每轮 {d["stops"]}/24 个请求以停止标记结束。所有轮次使用同一组 24 条历史。')
    print("时间单位为 ms，上传为十进制 GB。胜出指 delta 对本行方法每秒达标更高的期限组合数。"
          "十二组期限使用相同交付时间，不能算作十二次重复。\n")
    for rate,g in d["rates"].items():
        print("## "+("20 GB/s 主机提交限额" if rate else "不限速")+"\n")
        print("| 路径 | 在场达标 | 新到达标 | 每秒达标 | token/s | 首项 P95 | 完成 P95 | 在场完成均值 | 根就绪 | 图数 | 上传 | 胜出 / 12 |")
        print("|---|"+"---:|"*11)
        for a,v in g["summary"].items():
            won=g["wins"][a] if a!="delta" else "—"
            print(f'| {a} | {v["warm_hits"]}/8 | {v["cold_hits"]}/16 | {v["rate"]:.3f} | '
                  f'{v["tps"]:.2f} | {v["first95"]:.1f} | {v["p95"]:.1f} | {v["resident"]:.1f} | '
                  f'{v["root_ms"]:.1f} | {v["graphs"]} | {v["uploads"]/1e9:.3f} | {won} |')
        print("\n| 候选对对照 | 增 / 减 | 每秒达标 | token/s | 首项 P95 | 完成 P95 | 在场完成 | 上传 |")
        print("|---|"+"---:|"*7)
        for k,v in g["pairs"].items():
            vals=" | ".join(f"{v[t]:+.2f}%" for t in ("rate","tps","first95","p95","resident","uploads"))
            print(f'| {k} | {v["gain"]} / {v["loss"]} | {vals} |')
        print()
    print("首项和完成 P95 仅计算 16 个新到请求。每秒达标计入在场与新到，分母为队列排空时间。")
    print("首项期限取 300、500、750、1000，随后每项增加 75、100、150，主表取 500 与 100。")


if __name__=="__main__":
    result=report(Path(sys.argv[1]))
    if "--table" in sys.argv:
        table(result)
    else:
        print(json.dumps(result,indent=2))
