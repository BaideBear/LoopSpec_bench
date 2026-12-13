"""Aggregate measured timelines without dropping long steps or weighting by wins."""
from pathlib import Path
from statistics import mean
import json
import sys
from pool_policy import ARMS


def summarize(root,ns):
    samples={k:[] for k in ARMS}
    for n in ns:
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert a["outputs"]==16*sum(d["work"])
        for order,x in enumerate(a["samples"],1):
            x.update(batch=n,order_index=order,tokens=sum(d["work"]))
            samples[x["arm"]].append(x)
    result={}
    for k,group in samples.items():
        total=sum(x["ms"] for x in group)/1000
        hits=sum(len(x["passed"]) for x in group)
        result[k]=dict(hits=hits,rate=hits/total,tps=sum(x["tokens"] for x in group)/total,
                       ten=sum(x["ten"] for x in group),graphs=sum(x["graphs"] for x in group),
                       busy=sum(x["rows"] for x in group)/(32*sum(x["graphs"] for x in group)),
                       late=sum(t>500 for x in group for t in x["waits"]),
                       slow=sum(x["long"] for x in group),
                       **{key:mean(x[key] for x in group) for key in
                          ("first","p95","resident","reloads","uploads","ms","blocked","gc_ms")})
    pairs={}
    for left,right in (("pool","nine"),("pool","rank9"),("pool","lru"),("pool","twins"),
                       ("pool","eight"),("pool","guard"),("guard","nine"),
                       ("guard","rank9"),("rank9","nine"),("nine","eight"),("roll","nine")):
        contrast=[]
        for a,b in zip(samples[left],samples[right],strict=True):
            assert (a["batch"],a["rep"])==(b["batch"],b["rep"])
            gain=set(a["passed"])-set(b["passed"])
            loss=set(b["passed"])-set(a["passed"])
            end=[s[-1]-t[-1] for s,t in zip(a["times"],b["times"],strict=True)]
            contrast.append(dict(batch=a["batch"],rep=a["rep"],delta=end,
                         rate=100*(len(a["passed"])*b["ms"]/(len(b["passed"])*a["ms"])-1),
                         gained=sorted(gain),lost=sorted(loss),long=a["long"] or b["long"]))
        deltas=[v for row in contrast for v in row["delta"]]
        pairs[left+" vs "+right]=dict(runs=contrast,gain=sum(len(x["gained"]) for x in contrast),
                 loss=sum(len(x["lost"]) for x in contrast),faster=sum(t< -250 for t in deltas),
                 slower=sum(t>250 for t in deltas),worst=max(deltas),
                 **{key:100*(result[left][key]/result[right][key]-1) for key in
                    ("rate","tps","first","p95","resident","uploads")})
    return dict(batches=ns,summary=result,pairs=pairs,
                per_run=[{k:v for k,v in x.items() if k not in ("times","waits","order")}
                         for group in samples.values() for x in group])


def report(root,last):
    seen=set()
    ids=set()
    prior={}
    online=set()
    total=outputs=0
    sources=None
    for stem in ("sweep01","sweep02",*(f"traffic{i:02}" for i in range(1,last+1))):
        d=json.loads((root/(stem+".json")).read_text())
        if stem.startswith("traffic"):
            a=json.loads((root/(stem+"_audit.json")).read_text())
            total+=a["runs"]
            outputs+=a["outputs"]
            n=int(stem[7:])
            if n>=85:
                if n==85:
                    sources=d["sources"]
                    assert set(d["inputs"])<=seen
                else:
                    assert seen.isdisjoint(d["inputs"]) and d["sources"]==sources
                prior[stem]=len(ids.intersection(d["ids"]))
            online.update(d["inputs"])
        seen.update(d["inputs"])
        ids.update(d["ids"])
    data=dict(through=last,online=len(online),with_micro=len(seen),prior=prior,
              runs=total,outputs=outputs,dev=summarize(root,[85]))
    if last>85:
        data["new"]=summarize(root,list(range(86,last+1)))
    return data


def table(data):
    for tag,label in (("dev","开发"),("new","新输入")):
        if tag not in data:
            continue
        d=data[tag]
        print(f'## {label}，每组 {len(d["batches"])*96} 次会话')
        print()
        print("| 方法 | 达标 | 每秒达标 | 每秒输出 | 首项 ms | 完成 P95 ms | 原有完成 ms | 上传 GB/轮 | 重载段/轮 | 十路图步 | 行利用率 | 超时入场 |")
        print("|---|"+"---:|"*11)
        for k,x in d["summary"].items():
            print(f'| {k} | {x["hits"]} | {x["rate"]:.3f} | {x["tps"]:.2f} | {x["first"]:.1f} | '
                  f'{x["p95"]:.1f} | {x["resident"]:.1f} | {x["uploads"]/1e9:.2f} | {x["reloads"]:.1f} | '
                  f'{x["ten"]}/{x["graphs"]} | {100*x["busy"]:.1f}% | {x["late"]} |')
        print()
        print("| 配对 | 每秒达标 | 各轮 | 每秒输出 | 完成 P95 | 原有完成 | 上传 | 达标增 / 减 | 提前 / 推迟 250 ms 以上 | 最长推迟 ms |")
        print("|---|"+"---:|"*9)
        for k,x in d["pairs"].items():
            mark=" / ".join(f'{v["rate"]:+.1f}%'+("*" if v["long"] else "") for v in x["runs"])
            print(f'| {k} | {x["rate"]:+.2f}% | {mark} | {x["tps"]:+.2f}% | {x["p95"]:+.2f}% | '
                  f'{x["resident"]:+.2f}% | {x["uploads"]:+.2f}% | {x["gain"]} / {x["loss"]} | '
                  f'{x["faster"]} / {x["slower"]} | {x["worst"]:.1f} |')
        print()
        print("| 批次 | 顺位 | 方法 | 达标 | 排空 ms | 最长步 ms | GC 总计 ms | 无行等待 ms |")
        print("|---:|---:|---|---:|---:|---:|---:|---:|")
        for x in sorted(d["per_run"],key=lambda x:(x["batch"],x["order_index"])):
            print(f'| {x["batch"]} | {x["order_index"]} | {x["arm"]} | {len(x["passed"])} | '
                  f'{x["ms"]:.1f} | {x["high"]:.1f} | {x["gc_ms"]:.1f} | {x["blocked"]:.2f} |')
        if tag=="dev" and "new" in data:
            print()


if __name__=="__main__":
    data=report(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        table(data)
    else:
        print(json.dumps(data,indent=2))
