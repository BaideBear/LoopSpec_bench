"""Use the same new-request IDs for each paired timing and deadline outcome."""
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import p95
from audit_chain_runtime import ARMS
from rolling_report import report

PAIRS=(("fifo_first","fifo_serial"),("fifo_first","fifo_one"),("fifo_first","fifo_full"),
       ("fifo_sweep","fifo_serial"),("fifo_sweep","fifo_full"),("fifo_one","fifo_full"),
       ("first","serial"),("first","one"),("sweep","serial"),("sweep","one"))


def study(root,numbers,arms=ARMS,pairs_to_compare=PAIRS):
    out=report(root,numbers,arms,pairs_to_compare)
    samples=[]
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        assert d["repeats"]==2
        for r in d["runs"]:
            k=r["arm"]
            v=a["arms"][k][r["rep"]]
            slots=v["detail"]
            groups=[x for x in slots.values()]
            combined=[int(j) for j,x in slots.items()
                      if any(ids!=[0] for ids in x.get("positions",[]))]
            multi=[int(j) for j,x in slots.items() if any(size>1 for _,_,size in x["groups"])]
            merged=[int(j) for j,x in slots.items() if any(w>1 for _,w,_ in x["groups"])]
            at=d["arrivals"]
            xs=[[u-b for u in times] for times,b in zip(r["times"],at,strict=True)][8:]
            regular=[(now,j) for now,ops,*_ in r["events"] for i,j,_ in ops if i<8]
            assert [j for _,j in regular]==v["order"]
            starts={j:now for now,j in regular}
            starts.update({int(j):x["at"] for j,x in slots.items()})
            row=dict(batch=n,arm=k,rep=r["rep"],order=v["order"],timings=xs,passed=v["passed"],
                     combined=combined,multi=multi,merged=merged,rate=1000*len(v["passed"])/v["ms"],
                     metrics=dict(first=mean(u[0] for u in xs),first95=p95([u[0] for u in xs]),
                         third=mean(u[2] for u in xs),third95=p95([u[2] for u in xs]),
                         finish=mean(u[-1] for u in xs),finish95=p95([u[-1] for u in xs]),
                         max_first=max(u[0] for u in xs),resident=v["old_finish"]),
                     visits=dict(staged=len(groups),early=v["early"],rows=sum(x["guest_rows"] for x in groups),
                         grouped=len(combined),final_groups=len(merged),delivered_multi=len(multi),
                         tied=sum(x["ties"] for x in groups),rejected=sum(x["rejected"] for x in groups),
                         missed_first=sum(u[0]>500 for u in xs),expired=sum(starts[j]>at[j]+500 for j in starts),
                         sent_before=sum(x["early"]>0 for x in groups),restored=sum(x["restored"]=="resume" for x in groups),
                         admitted_after=sum(x["early"]>=2 for x in groups)))
            samples.append(row)
    for name,z in out["summary"].items():
        vs=[r for r in samples if r["arm"]==name]
        z.update({key:mean(x["metrics"][key] for x in vs) for key in vs[0]["metrics"]})
        z["visits"]={key:sum(x["visits"][key] for x in vs) for key in vs[0]["visits"]}
        assert z["new_p95"]==z["finish95"]
    for left,right in pairs_to_compare:
        z=out["contrasts"][left+" vs "+right]
        pairs=[]
        for u in (r for r in samples if r["arm"]==left):
            v,=[s for s in samples if s["arm"]==right and (s["batch"],s["rep"])==(u["batch"],u["rep"])]
            diff=sum(x!=y for x,y in zip(u["order"],v["order"],strict=True))
            if left.startswith("fifo"):
                assert not diff
            def delta(index):
                return [x[index]-y[index] for x,y in zip(u["timings"],v["timings"],strict=True)]
            changed=set(u["combined"])
            new=set(u["passed"])-set(v["passed"])
            old=set(v["passed"])-set(u["passed"])
            pairs.append(dict(batch=u["batch"],rep=u["rep"],order_changes=diff,
                rate=100*(u["rate"]/v["rate"]-1),gained=sorted(new),lost=sorted(old),
                on_group_gain=sorted(changed&new),on_group_loss=sorted(changed&old),
                first_ms=delta(0),third_ms=delta(2),last_ms=delta(-1)))
        z["runs"]=pairs
        for field in ("first_ms","third_ms","last_ms"):
            delta=[x for p in pairs for x in p[field]]
            z[field]=dict(mean=mean(delta),better_40=sum(x< -40 for x in delta),
                          worse_40=sum(x>40 for x in delta),worst=max(delta),best=min(delta))
    out["samples"]=samples
    return out


def read(root,last):
    assert 75<=last<=77
    seen=set()
    questions=set()
    for n in ("sweep01","sweep02",*(f"traffic{j:02}" for j in range(1,75))):
        d=json.loads((root/(n+".json")).read_text())
        seen.update(d["inputs"])
        questions.update(d["ids"])
    overlap={}
    for n in range(75,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["cfg"]==dict(seed={75:135,76:139,77:140}[n],cap=8,initial=8,hot=2,
            pattern="fast",length=1024,backed=True,tick_ms=40.,copy_ms=200/3,n=24,warm=12,
            horizon_ms=4000,stagger=True,committed=10)
        if n==75:
            old=json.loads((root/"traffic73.json").read_text())
            for key in ("cfg","inputs","origins","ids","initial","pre_drop","work","base",
                        "reference","arrivals","committed_only","stops","model","cohort","device"):
                assert d[key]==old[key],key
        else:
            assert not seen.intersection(d["inputs"])
        overlap[n]=len(questions.intersection(d["ids"]))
        questions.update(d["ids"])
        seen.update(d["inputs"])
    out=dict(histories_including_micro=len(seen),prior_question_ids=overlap,
             dev=study(root,[75]))
    if last>75:
        out["new"]=study(root,range(76,last+1))
    return out


def show(out):
    for tag,title in (("dev","开发输入"),("new","留出输入")):
        if tag not in out:
            continue
        if tag=="new":
            print()
        v=out[tag]
        count=len(v["batches"])*96
        print(f"## {title}，每种方法 {count} 次会话")
        print()
        print("| 方法 | 前缀达标 | 每秒达标 | 间隔达标 | 输出每秒 | 主机 GB/轮 | 原有完成 ms | 新到首项均值 ms | 第三项均值 ms | 首项 P95 | 第三项 P95 | 完成 P95 |")
        print("|---|"+"---:|"*11)
        for k,x in v["summary"].items():
            print(f'| {k} | {x["passed"]} | {x["rate"]:.3f} | {x["gaps"]} | {x["tps"]:.1f} | '
                  f'{x["host"]/1e9:.2f} | {x["resident"]:.1f} | {x["first"]:.1f} | {x["third"]:.1f} | '
                  f'{x["first95"]:.1f} | {x["third95"]:.1f} | {x["finish95"]:.1f} |')
        print()
        print("| 方法 | 暂存会话 | 提前交付项 | 用过分组 | 暂存区合并读出 | 同时交付多项 | 同深度重入 | 出错截断 | 调度前超时 | 首项超时 |")
        print("|---|"+"---:|"*9)
        for k,x in v["summary"].items():
            keys=("staged","early","grouped","final_groups","delivered_multi","tied","rejected","expired","missed_first")
            print("| "+k+" | "+" | ".join(str(x["visits"][q]) for q in keys)+" |")
        print()
        print("| 配对 | 每秒达标 | 输出每秒 | 主机流量 | 达标增 / 减 | 第三项均值差 ms | 第三项提前 / 推迟超过 40 ms | 完成 P95 | 每轮每秒达标变化 |")
        print("|---|"+"---:|"*8)
        for k,x in v["contrasts"].items():
            changes=" / ".join(f'{q["rate"]:+.1f}%' for q in x["runs"])
            third=x["third_ms"]
            print(f'| {k} | {x["rate"]:+.2f}% | {x["tps"]:+.2f}% | {x["host"]:+.2f}% | '
                  f'{x["gained"]} / {x["lost"]} | {third["mean"]:+.1f} | {third["better_40"]} / '
                  f'{third["worse_40"]} | {x["new_p95"]:+.2f}% | {changes} |')


if __name__=="__main__":
    out=read(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(out)
    else:
        print(json.dumps(out,indent=2))
