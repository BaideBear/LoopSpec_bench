"""Delivery continuity before the first two R32 outputs, paired by user and run."""
import json
from pathlib import Path
from statistics import mean
import sys
from cover_policy import ARMS

PAIRS=(("cover","both"),("cover","cover9"),("both","finish9"),
       ("finish9","rank9"),("cover9","finish9"),("cover","rank9"),
       ("cover","pool"),("pool","rank9"),("both","pool"))


def report(root,last):
    assert last in (89,90)
    groups={k:[] for k in ARMS}
    total=outputs=0
    for n in range(89,last+1):
        a=json.loads((root/f"cover{n}_audit.json").read_text())
        total+=a["runs"]
        outputs+=a["outputs"]
        assert a["runs"]==len(a["samples"])==12
        for i,x in enumerate(a["samples"],1):
            groups[x["arm"]].append({**x,"batch":n,"seq":i,"tokens":a["outputs"]//12})
    summary={}
    for k,g in groups.items():
        users=[u for x in g for u in x["gaps"][8:]]
        t=sum(x["ms"] for x in g)/1000
        hits=sum(len(x["passed"]) for x in g)
        assert hits==sum(not u["fail"] for x in g for u in x["gaps"])
        summary[k]=dict(hits=hits,rate=hits/t,tps=sum(x["tokens"] for x in g)/t,
            stalls=[sum(u["wait"][i] for u in users) for i in (0,1)],
            spent=[mean(u["ms"][i] for u in users) for i in (0,1)],
            stalled=sum(any(u["wait"]) for u in users),
            first_miss=[sum(min(3,u["fail"])==i for u in users) for i in (1,2,3)],
            start=mean(u["start"] for u in users),second=mean(u["second"] for u in users),
            reloads=sum(x["reloads"] for x in g),tenth=sum(x["emitted10"] for x in g),
            **{z:mean(x[z] for x in g) for z in ("p95","resident","first","first95","uploads")})
    pairs={}
    for l,r in PAIRS:
        rows=[]
        for a,b in zip(groups[l],groups[r],strict=True):
            assert (a["batch"],a["rep"])==(b["batch"],b["rep"])
            diff=[]
            for u,v in zip(a["gaps"],b["gaps"],strict=True):
                assert u["j"]==v["j"]
                j=u["j"]
                diff.append(dict(j=j,gain=int(not u["fail"])-int(not v["fail"]),
                     first=u["first"]-v["first"],second=u["second"]-v["second"],
                     stalls=sum(u["wait"])-sum(v["wait"]),
                     end=(a["times"][j-8][-1]-b["times"][j-8][-1]) if j>=8 else None))
            rows.append(dict(batch=a["batch"],rep=a["rep"],long=a["long"] or b["long"],
                      rate=100*(len(a["passed"])*b["ms"]/(len(b["passed"])*a["ms"])-1),users=diff))
        new=[v for x in rows for v in x["users"] if v["j"]>=8]
        pairs[l+" vs "+r]=dict(runs=rows,
                 gain=sum(v["gain"]==1 for x in rows for v in x["users"]),
                 loss=sum(v["gain"]==-1 for x in rows for v in x["users"]),
                 faster=sum(v["end"]< -250 for v in new),slower=sum(v["end"]>250 for v in new),
                 worst=max(v["end"] for v in new),
                 **{z:100*(summary[l][z]/summary[r][z]-1) for z in
                     ("rate","tps","p95","resident","first","second","uploads")})
    log=sorted([dict(batch=x["batch"],seq=x["seq"],arm=k,ms=x["ms"],high=x["high"],gc=x["gc_ms"],
               stalls=sum(sum(u["wait"]) for u in x["gaps"][8:]),hits=len(x["passed"]))
               for k,g in groups.items() for x in g],key=lambda x:(x["batch"],x["seq"]))
    return dict(last=last,runs=total,outputs=outputs,summary=summary,pairs=pairs,log=log)


def table(data):
    print(f'每组 {data["runs"]*8} 次会话。新到者每组 {data["runs"]*40//6} 次。')
    print()
    print("| 方案 | 达标 | 每秒达标 | 每秒输出 | 首项 ms | 第二项 ms | 完成 P95 ms | 原有完成 ms | 上传 GB/轮 | 重载 |")
    print("|---|"+"---:|"*9)
    for k,x in data["summary"].items():
        print(f'| {k} | {x["hits"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | {x["first"]:.1f} | '
              f'{x["second"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | {x["uploads"]/1e9:.2f} | {x["reloads"]} |')
    print()
    print("| 方案 | 到达至推进 ms | 中途等候人次 | 首项 / 第二项前等待步数 | 两段等待均值 ms | 首次失约在第 1 / 2 / 后续项 | 第十路确认项 |")
    print("|---|"+"---:|"*6)
    for k,x in data["summary"].items():
        def show(key):
            return " / ".join(map(str,x[key]))
        print(f'| {k} | {x["start"]:.1f} | {x["stalled"]} | {show("stalls")} | '
              f'{x["spent"][0]:.1f} / {x["spent"][1]:.1f} | {show("first_miss")} | {x["tenth"]} |')
    print()
    print("| 比较 | 每秒达标 | 各轮变化 | 每秒输出 | 完成 P95 | 原有完成 | 上传 | 达标增 / 减 | 提前 / 推迟超 250 ms | 最长推迟 ms |")
    print("|---|"+"---:|"*9)
    for k,x in data["pairs"].items():
        changes=" / ".join(f'{v["rate"]:+.1f}%'+("*" if v["long"] else "") for v in x["runs"])
        print(f'| {k} | {x["rate"]:+.2f}% | {changes} | {x["tps"]:+.2f}% | {x["p95"]:+.2f}% | '
              f'{x["resident"]:+.2f}% | {x["uploads"]:+.2f}% | {x["gain"]} / {x["loss"]} | '
              f'{x["faster"]} / {x["slower"]} | {x["worst"]:.1f} |')
    print()
    print("| 批次 | 顺位 | 方案 | 达标 | 等待步 | 排空 ms | 最长步 ms | GC ms |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|")
    for x in data["log"]:
        print(f'| {x["batch"]} | {x["seq"]} | {x["arm"]} | {x["hits"]} | {x["stalls"]} | '
              f'{x["ms"]:.1f} | {x["high"]:.1f} | {x["gc"]:.1f} |')


if __name__=="__main__":
    summary=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(summary)
    else:
        print(json.dumps(summary,indent=2))
