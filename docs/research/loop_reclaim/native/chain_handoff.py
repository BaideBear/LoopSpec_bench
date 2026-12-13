"""Which saved positions actually mature together after a full slot takes over?"""
from collections import Counter
from pathlib import Path
from statistics import mean,median
import json
import sys

from chain_report import PAIRS,ARMS


def handoffs(d,r,a):
    # Reconstruct the readouts of the original in-flight positions.
    # A later correction or a newly proposed token is not a staged guess.
    traces={}
    for key,x in a["detail"].items():
        j=int(key)
        c=len(d["base"][j])
        ids=d["candidates"][j]
        ref=d["reference"][j]
        k=min(len(ids),3)
        exact=next((i for i in range(1,k) if ids[i]!=ref[c+i-1]),k)
        t=r["times"][j]
        assert sum(u<=x["full"] for u in t)==x["early"]
        assert x["early"]<=exact
        times=t[x["early"]:exact]
        pairs=[i for i in range(x["early"]+1,exact) if t[i]==t[i-1]]
        staged_pairs=[i for i in range(1,x["early"]) if t[i]==t[i-1]]
        assert bool(staged_pairs)==any(v[2]>1 for v in x["groups"])
        if pairs:
            assert x["ties"]
        # The first three outputs include the correction when a proposal
        # fails. Preserve its time, but don't label an unverified suffix as a hit.
        traces[j]=dict(stage=x["at"],full=x["full"],start=x["selected"],resume=x["promoted_path"],
                       ties=x["ties"],combined=any(ids!=[0] for ids in x.get("positions",[])),
                       exact=exact,short=exact<k,early=x["early"],staged=staged_pairs,after=pairs,
                       admission_delay=x["full"]-d["arrivals"][j],budget=x["full"]-x["at"],
                       first_after=(times[0]-x["full"] if times else None),
                       third_from_full=t[2]-x["full"],layers=len(x["loaded"])*32+4)
    return traces


def analyze(root,numbers):
    data=[]
    counts={k:Counter() for k in ARMS}
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        for rep in (0,1):
            rec=dict(batch=n,rep=rep,arms={})
            for r in d["runs"]:
                if r["rep"]!=rep:
                    continue
                k=r["arm"]
                v=a["arms"][k][rep]
                h=handoffs(d,r,v)
                for x in h.values():
                    counts[k].update(visits=1,combined=int(x["combined"]),ties=int(x["ties"]),
                                     early_multi=int(bool(x["staged"])),late_multi=int(bool(x["after"])),
                                     early_pairs=len(x["staged"]),late_pairs=len(x["after"]),
                                     short=int(x["short"]),untouched=int(not x["combined"]))
                dt=[end-now for now,_,_,_,_,rows,end in r["events"] if rows]
                mx=max(dt)
                assert mx==v["max_tick"]
                full={j:now for now,ops,*_ in r["events"] for i,j,_ in ops if i<8}
                rec["arms"][k]=dict(peak=mx,median=median(dt),head=dt.index(mx),ratio=mx/median(dt),
                                     passed=len(v["passed"]),ms=r["ms"],tokens=sum(d["work"]),
                                     host=v["host"],handoffs=h,
                                     full=[full[j] for j in range(8,48)],
                                     first=[t[0] for t in r["times"][8:]],
                                     third=[t[2] for t in r["times"][8:]],
                                     finish=[t[-1] for t in r["times"][8:]])
            data.append(rec)
    effects={}
    for left,right in PAIRS:
        groups={}
        for z in data:
            u,v=[z["arms"][k] for k in (left,right)]
            for idx in range(40):
                j=idx+8
                x=u["handoffs"].get(j)
                kind=("scratch_multi" if x and x["staged"] else
                      "promoted_multi" if x and x["after"] else
                      "tried" if x and x["combined"] else "others")
                for key in (kind,"all"):
                    delta=groups.setdefault(key,[])
                    record={k:u[k][idx]-v[k][idx] for k in ("full","first","third","finish")}
                    record.update(batch=z["batch"],rep=z["rep"],j=j,residual=record["third"]-record["full"])
                    delta.append(record)
        summary={}
        for key,delta in groups.items():
            summary[key]=dict(n=len(delta),**{k:mean(x[k] for x in delta)
                              for k in ("full","first","third","finish","residual")})
        sensitivity={}
        for factor in (0,2,3):
            keep=[z for z in data if not factor or max(z["arms"][k]["ratio"] for k in (left,right))<=factor]
            if not keep:
                continue
            def rate(k):
                return sum(z["arms"][k]["passed"] for z in keep)/sum(z["arms"][k]["ms"] for z in keep)
            sensitivity[factor]=dict(pairs=len(keep),change=100*(rate(left)/rate(right)-1))
        effects[left+" vs "+right]=dict(summary=summary,sensitivity=sensitivity)
    return dict(counts=counts,effects=effects,detail=data)


def display(out):
    for name,title in (("dev","开发输入"),("new","留出输入")):
        if name not in out:
            continue
        if name=="new":
            print()
        print("## "+title)
        print()
        print("| 方法 | 暂存 | 尝试合并 | 等深重入 | 暂存区同时交付 | 重入后同时交付 | 所存候选含错猜 |")
        print("|---|"+"---:|"*6)
        for k,c in out[name]["counts"].items():
            if c["visits"]:
                print(f'| {k} | {c["visits"]} | {c["combined"]} | {c["ties"]} | {c["early_multi"]} | {c["late_multi"]} | {c["short"]} |')
        print()
        print("| 配对 | 全部每秒达标变化 | 剔除超两倍长步整对 | 重入后同时交付人数 | 这些人的入场差 ms | 第三项差 ms | 其余未尝试者的第三项差 ms |")
        print("|---|"+"---:|"*6)
        for k,v in out[name]["effects"].items():
            m=v["summary"].get("promoted_multi")
            if m is None:
                continue
            s=v["sensitivity"]
            kept=f'{s[2]["change"]:+.2f}% ({s[2]["pairs"]})' if 2 in s else "—"
            other=v["summary"]["others"]
            print(f'| {k} | {s[0]["change"]:+.2f}% | {kept} | {m["n"]} | {m["full"]:+.1f} | '
                  f'{m["third"]:+.1f} | {other["third"]:+.1f} |')


if __name__=="__main__":
    root,last=Path(sys.argv[1]),int(sys.argv[2])
    out=dict(dev=analyze(root,[75]))
    if last>75:
        out["new"]=analyze(root,range(76,last+1))
    if "--table" in sys.argv:
        display(out)
    else:
        print(json.dumps(out,indent=2))
