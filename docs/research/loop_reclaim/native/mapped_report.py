"""Report end-to-end paired effects and transfer-to-delivery timings separately."""
from pathlib import Path
from statistics import mean,median
import json
import sys
from audit_mapped import ARMS

PAIR=(("relay","copy"),("relay","slots"),("relay","preload"),("relay","flat"),
      ("relay","rename"),("rename","copy"),("preload","late"),("flat","reserve"),
      ("reserve","slots"),("late","slots"),("preload","flat"))


def analyze(root,numbers):
    samples={name:[] for name in ARMS}
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        for r,x in zip(d["runs"],a["samples"],strict=True):
            assert (r["arm"],r["rep"])==(x["arm"],x["rep"])
            durations=[end-now for now,_,_,_,_,rows,end in r["events"] if rows]
            first_full={}
            for j0,(_,ops,_,_,masks,rows,end) in enumerate(r["events"]):
                for i,j,act in ops:
                    if act not in ("admit","reserved","enter"):
                        continue
                    k=next((k for u,p,k in rows if u==i),0)
                    first_full[j]=[j0,k,masks[i]]
            assert sorted(first_full)==list(range(8,48))
            x.update(batch=n,outputs=sum(d["work"]),long=max(durations)>2*median(durations),
                     max_step=max(durations),second=mean(t[1] for t in x["times"]),
                     rate=1000*len(x["passed"])/x["ms"])
            for z in x["trace"]:
                if "full" not in z:
                    continue
                j=z["new"]
                z["width"]=first_full[j][1]
                z["mask"]=first_full[j][2]
                z["relative"]=[t-z["full"] for t in r["times"][j][:4]]
                z["met"]=j in x["passed"]
            samples[r["arm"]].append(x)
    summary={}
    for name,rows in samples.items():
        total=sum(x["ms"] for x in rows)/1000
        passed=sum(len(x["passed"]) for x in rows)
        turns=[z for x in rows for z in x["trace"]]
        used=[z for z in turns if "full" in z]
        early=[z for z in used if "early" in z]
        summary[name]=dict(passed=passed,rate=passed/total,tps=sum(x["outputs"] for x in rows)/total,
            visits=len(turns),canceled=len(turns)-len(used),early=len(early),second_in_graph=sum(
                z["width"]+int("early" in z)>=2 for z in used),worked=sum(z["width"]>0 for z in used),
            second_early=sum(z["width"]>0 for z in early),long=sum(x["long"] for x in rows),
            **{k:mean(x[k] for x in rows) for k in
               ("first","second","third","p95","resident","ticks","device","host")})
    pairs={}
    for left,right in PAIR:
        contrasts=[]
        for u,v in zip(samples[left],samples[right],strict=True):
            assert (u["batch"],u["rep"])==(v["batch"],v["rep"])
            a,b=set(u["passed"]),set(v["passed"])
            same=[]
            for x in u["trace"]:
                if "full" not in x:
                    continue
                j=x["new"]
                y=next((t for t in v["trace"] if t["old"]==x["old"] and t["new"]==j
                        and t["left"]==x["left"] and "full" in t),None)
                if y is None:
                    continue
                actual=[t-s for t,s in zip(u["times"][j-8],v["times"][j-8],strict=True)]
                relative=[t-s for t,s in zip(x["relative"],y["relative"],strict=True)]
                assert all(abs(actual[i]-relative[i]-x["full"]+y["full"])<1.e-5 for i in range(4))
                same.append(dict(job=j,old=x["old"],early="early" in x,other_early="early" in y,
                                 actual=actual[:4],relative=relative,finish=actual[-1],
                                 admit=x["full"]-y["full"],changed=int(j in a)-int(j in b)))
            end=[s[-1]-t[-1] for s,t in zip(u["times"],v["times"],strict=True)]
            contrasts.append(dict(batch=u["batch"],rep=u["rep"],rate=100*(u["rate"]/v["rate"]-1),
                gained=sorted(a-b),lost=sorted(b-a),end=end,same=same,long=u["long"] or v["long"],
                order=sum(i!=j for i,j in zip(u["admitted"],v["admitted"],strict=True))))
        common=[z for r in contrasts for z in r["same"]]
        times=[t for r in contrasts for t in r["end"]]
        pairs[left+" vs "+right]=dict(runs=contrasts,
            **{k:100*(summary[left][k]/summary[right][k]-1) for k in ("rate","tps","p95","resident","host")},
            gained=sum(len(r["gained"]) for r in contrasts),lost=sum(len(r["lost"]) for r in contrasts),
            faster=sum(t< -250 for t in times),slower=sum(t>250 for t in times),worst=max(times),
            common=len(common),absolute=[mean(z["actual"][i] for z in common) for i in range(4)] if common else [],
            relative=[mean(z["relative"][i] for z in common) for i in range(4)] if common else [])
    return dict(batches=list(numbers),summary=summary,pairs=pairs,samples=samples)


def read(root,last):
    assert 82<=last<=84
    seen=set()
    ids=set()
    overlap={}
    model=None
    for stem in ("sweep01","sweep02",*(f"traffic{n:02}" for n in range(1,last+1))):
        d=json.loads((root/(stem+".json")).read_text())
        if stem in ("traffic82","traffic83","traffic84"):
            if stem=="traffic82":
                model=(d["sources"],d["cohort"],d["model"],d["device"])
            else:
                assert seen.isdisjoint(d["inputs"])
                assert model==(d["sources"],d["cohort"],d["model"],d["device"])
            overlap[stem]=len(ids.intersection(d["ids"]))
        seen.update(d["inputs"])
        ids.update(d["ids"])
    result=dict(histories_with_micro=len(seen),prior_question_ids=overlap,dev=analyze(root,[82]))
    if last>82:
        result["new"]=analyze(root,range(83,last+1))
    return result


def show(result):
    for tag,label in (("dev","开发"),("new","留出")):
        if tag not in result:
            continue
        v=result[tag]
        if tag=="new":
            print()
        print(f'## {label}输入，每种策略 {96*len(v["batches"])} 次会话')
        print()
        print("| 方法 | 达标 | 每秒达标 | 输出每秒 | 首项 ms | 第二项 ms | 第三项 ms | 完成 P95 ms | 原有完成 ms | 每轮上传 GB | 每轮设备交接 GB |")
        print("|---|"+"---:|"*10)
        for k,x in v["summary"].items():
            print(f'| {k} | {x["passed"]} | {x["rate"]:.3f} | {x["tps"]:.1f} | {x["first"]:.1f} | '
                  f'{x["second"]:.1f} | {x["third"]:.1f} | {x["p95"]:.1f} | {x["resident"]:.1f} | '
                  f'{x["host"]/1e9:.2f} | {x["device"]/1e9:.2f} |')
        print()
        print("| 方法 | 绑定 | 撤销 | 提前确认 | 入场当步执行 | 当步推进到第二项 | 其中首项已确认 | 含长步轮次 |")
        print("|---|"+"---:|"*7)
        for k,x in v["summary"].items():
            print("| "+k+" | "+" | ".join(str(x[h]) for h in
                  ("visits","canceled","early","worked","second_in_graph","second_early","long"))+" |")
        print()
        print("| 配对 | 每秒达标 | 各次配对 | 输出每秒 | 完成 P95 | 达标增 / 减 | 完成提前 / 推迟超过 250 ms | 最长推迟 ms |")
        print("|---|"+"---:|"*7)
        for k,x in v["pairs"].items():
            rates=" / ".join(f'{r["rate"]:+.1f}%'+("*" if r["long"] else "") for r in x["runs"])
            print(f'| {k} | {x["rate"]:+.2f}% | {rates} | {x["tps"]:+.2f}% | {x["p95"]:+.2f}% | '
                  f'{x["gained"]} / {x["lost"]} | {x["faster"]} / {x["slower"]} | {x["worst"]:.1f} |')
        print()
        print("| 配对 | 同一交接 | 前四项平均差 ms | 扣除入场时刻差 ms |")
        print("|---|---:|---:|---:|")
        for k,x in v["pairs"].items():
            if x["common"]:
                def fmt(key):
                    return " / ".join(f"{v:+.1f}" for v in x[key])
                print(f'| {k} | {x["common"]} | {fmt("absolute")} | {fmt("relative")} |')


if __name__=="__main__":
    result=read(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(result)
    else:
        print(json.dumps(result,indent=2))
