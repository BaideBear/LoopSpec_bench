"""Rescore the unchanged service times and count paired differences within each history."""
import json
from pathlib import Path
from statistics import mean,median
import sys
from wire_policy import ARMS as MODES
from wire_live_report import PAIRS


def score(root,last,rate):
    samples=[]
    for n in range(101,last+1):
        for o in (0,1):
            raw=json.loads((root/f"wire{n}_{o}.json").read_text())
            data=json.loads((root/f"wire{n}_{o}_audit.json").read_text())
            for row,x in zip(raw["runs"],data["samples"],strict=True):
                if row["rate"]!=rate:
                    continue
                times=row["times"]
                arrival=raw["arrivals"]
                need={inc:[max(t-a-k*inc for k,t in enumerate(ts)) for ts,a in zip(times,arrival,strict=True)]
                      for inc in (75,100,150)}
                passed=[j for j,t in enumerate(need[100]) if t<=500]
                assert x["passed"]==passed and row["policy"]==x["arm"]
                samples.append(dict(n=n,mode=x["arm"],rep=o,need=need,ms=row["ms"],
                           hits=passed,cold=[t-a for t,a in zip([z[-1] for z in times[8:]],arrival[8:],strict=True)]))
    grouped={k:[v for v in samples if v["mode"]==k] for k in MODES}
    scores=[]
    for inc in (75,100,150):
        for first in (300,500,750,1000):
            table={}
            for mode,g in grouped.items():
                total=sum(v["ms"] for v in g)/1000
                hit=sum(t<=first for v in g for t in v["need"][inc])
                table[mode]=dict(rate=hit/total,hits=hit)
            scores.append(dict(inc=inc,first=first,table=table))
    def shifts(x,y):
        assert x["n"]==y["n"]
        s,t=set(x["hits"]),set(y["hits"])
        return dict(changes=len(s^t),gain=len(s-t),loss=len(t-s),
                    delay=[a-b for a,b in zip(x["cold"],y["cold"],strict=True)])
    def stat(pairs):
        events=[shifts(x,y) for x,y in pairs]
        delays=[abs(t) for x in events for t in x["delay"]]
        return dict(n=len(events),changes=sum(x["changes"] for x in events),
                    gain=sum(x["gain"] for x in events),loss=sum(x["loss"] for x in events),
                    median_abs_ms=median(delays),mean_abs_ms=mean(delays),
                    over250=sum(t>250 for t in delays),cold=len(delays))
    within={m:stat(zip(g[::2],g[1::2],strict=True)) for m,g in grouped.items()}
    p={}
    for a,b in PAIRS:
        assert [(x["n"],x["rep"]) for x in grouped[a]]==[(x["n"],x["rep"]) for x in grouped[b]]
        signed=[x["table"][a]["rate"]-x["table"][b]["rate"] for x in scores]
        p[a+" vs "+b]=stat(zip(grouped[a],grouped[b],strict=True))|dict(
            wins=sum(t>0 for t in signed),min_rate=min(signed),max_rate=max(signed))
    return dict(scores=scores,within=within,paired=p,samples=samples)


def show(d,rate):
    print("## "+("20 GB/s 限额" if rate else "不限速")+"\n")
    print("| 首项 ms | 增量 ms | "+" | ".join(MODES)+" |")
    print("|"+"---:|"*(2+len(MODES)))
    for x in d["scores"]:
        print(f'| {x["first"]} | {x["inc"]} | '+" | ".join(f'{t["rate"]:.3f}' for t in x["table"].values())+" |")
    print("\n### 正反序重复和不同方案之间的差异\n")
    print("| 相同方案正反序或同序不同方案 | 达标变化 / 请求轮次 | 新到完成差绝对值中位数 ms | 完成差绝对值超 250 ms / 新到轮次 | 每秒达标胜出 / 12 种期限 |")
    print("|---|---:|---:|---:|---:|")
    for name,x in (d["within"]|d["paired"]).items():
        wins=str(x["wins"]) if "wins" in x else "—"
        print(f'| {name} | {x["changes"]}/{x["n"]*24} | {x["median_abs_ms"]:.1f} | '
              f'{x["over250"]}/{x["cold"]} | {wins} |')


if __name__=="__main__":
    result={rate:score(Path(sys.argv[1]),int(sys.argv[2]),rate) for rate in (0,20)}
    if "--table" in sys.argv:
        print("# 沿用已交付的时间，按十二种期限复算每秒全程达标\n")
        for rate,d in result.items():
            show(d,rate)
            if rate==0:
                print()
    else:
        print(json.dumps(result,separators=(",",":")))
