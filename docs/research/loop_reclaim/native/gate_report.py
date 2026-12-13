"""Keep reused streams, held-out streams and paired effects separate."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import sys

from audit_gate import ARMS,CHECK
from audit_traffic import p95
from rolling_report import report,table
from split_queue import diagnose
from split_impact import collect,summary

PAIRS=(("predict_both","predict_guarded"),("predict_first","predict_guarded"),
       ("predict_idle_first","predict_first"),("predict_idle_both","predict_both"),
       ("predict_both","predict_first"),("guarded_first","joint_fifo"),
       ("lead_guarded","guarded_first"),("predict_guarded","lead_guarded"),
       *((k,b) for k in CHECK for b in ("guarded_first","joint_fifo")))


def check_inputs(root,last):
    seen=set()
    ids=set()
    overlap={}
    for n in range(1,last+1):
        d=json.loads((root/f"traffic{n:02}.json").read_text())
        if n>=71:
            assert d["cfg"]==dict(seed=n+62,cap=8,initial=8,hot=2,pattern="fast",length=1024,
                                 backed=True,tick_ms=40.,copy_ms=200/3,n=24,warm=12,
                                 horizon_ms=4000,stagger=True,committed=10)
            if n<73:
                old=json.loads((root/f"traffic{n-2}.json").read_text())
                for k in ("cfg","inputs","base","reference","initial","arrivals","work","stops",
                          "pre_drop","ids","origins","committed_only","cohort","model","device"):
                    assert d[k]==old[k],k
            else:
                assert seen.isdisjoint(d["inputs"])
            overlap[n]=len(ids.intersection(d["ids"]))
        seen.update(d["inputs"])
        ids.update(d["ids"])
    return dict(histories=len(seen),previous_questions=overlap)


def study(root,numbers):
    out=report(root,numbers,ARMS,PAIRS)
    queues=diagnose(root,numbers)
    rows=sum((collect(root,n) for n in numbers),[])
    for k in ARMS:
        stat=out["summary"][k]
        first=[]
        wait=Counter()
        for n in numbers:
            d=json.loads((root/f"traffic{n}.json").read_text())
            a=json.loads((root/f"traffic{n}_audit.json").read_text())
            for r in d["runs"]:
                if r["arm"]!=k:
                    continue
                v=a["arms"][k][r["rep"]]
                times=[t[0]-arr for t,arr in zip(r["times"],d["arrivals"],strict=True)]
                first.append(p95(times[8:]))
                failures=[next((i for i,t in enumerate(ts) if t>arr+500+100*i),None)
                          for ts,arr in zip(r["times"],d["arrivals"],strict=True)]
                assert [j for j,i in enumerate(failures) if i is None]==v["passed"]
                wait.update(miss_first=failures.count(0),
                            miss_later=sum(int(i is not None and i>0) for i in failures))
                if "waves" in v:
                    wait.update({x:v[x] for x in ("wait_ms","checks","waves","avoided")})
                    wait.update(v["uses"])
                    wait.update(delays=len(v["delays"]),busy=sum(x["full_busy"] for x in v["delays"]),
                                delayed_lanes=sum(x["width"] for x in v["delays"]))
                    for x in v["delays"]:
                        wait["later_"+x["eventual_use"]]+=1
        stat["first_p95"]=mean(first)
        assert stat["passed"]+wait["miss_first"]+wait["miss_later"]==len(numbers)*96
        if k in queues["summary"]:
            q=queues["summary"][k]
            assert q["issued"]==wait["checked"] and abs(q["ms"]-wait["wait_ms"])<1e-5
            wait.update(long=q["long"],long_behind=q["long_behind"])
        wait["max_wait_ms"]=max((e["wait_ms"] for e in queues["records"] if e["arm"]==k),default=0.)
        stat["gate"]=wait
    for l,b in PAIRS:
        x,y=[out["summary"][k] for k in (l,b)]
        pair=out["contrasts"][l+" vs "+b]
        pair.update(first_p95=100*(x["first_p95"]/y["first_p95"]-1),
                    wait_difference_ms=x["gate"]["wait_ms"]-y["gate"]["wait_ms"])
        pair["per_run"]=[]
        for r in rows:
            u,v=r[l],r[b]
            gained=set(u["passed"])-set(v["passed"])
            lost=set(v["passed"])-set(u["passed"])
            pair["per_run"].append(dict(batch=r["batch"],rep=r["rep"],
                rate=100*(summary([r],l)["rate"]/summary([r],b)["rate"]-1),
                gain_early=sorted(gained.intersection(u["advanced"])),
                loss_early=sorted(lost.intersection(u["advanced"])),
                slots_different=sum(i!=j for i,j in zip(u["order"],v["order"],strict=True))))
    out["waits"]=queues["records"]
    return out


def show(out):
    for name,title in [("reused","复用的输入"),("heldout","留出输入")]:
        if name not in out:
            continue
        print("# "+title)
        print()
        v=out[name]
        table(v,ARMS[1:])
        print()
        print("新到首项与完成时间分别按各轮 40 个新到请求取 P95 后求均值。上表新到 P95 指完成时间。等待是暂存行两段 GPU 事件间隔之和，按组累计。")
        print()
        print("| 方案 | 首项超时 | 后续首次超时 | 新到首项 P95 ms | 上传 | 取消上传 | 检查 | 延后 | 实际使用 | 等待超 1 ms | 等待合计 ms | 最长等待 ms |")
        print("|---|"+"---:|"*11)
        for k,s in v["summary"].items():
            w=s["gate"]
            print(f'| {k} | {w["miss_first"]} | {w["miss_later"]} | {s["first_p95"]:.1f} | '
                  f'{w["waves"]} | {w["avoided"]} | {w["checks"]} | {w["delays"]} | {w["checked"]} | '
                  f'{w["long"]} | {w["wait_ms"]:.3f} | {w["max_wait_ms"]:.3f} |')
        print()
        print("| 配对 | 每秒达标变化 | 每秒输出变化 | 传输变化 | 新到完成 P95 变化 | 新增达标 | 失去达标 | 各轮每秒达标变化 |")
        print("|---|"+"---:|"*7)
        for k,x in v["contrasts"].items():
            each=" / ".join(f'{u["rate"]:+.1f}%' for u in x["per_run"])
            print(f'| {k} | {x["rate"]:+.2f}% | {x["tps"]:+.2f}% | {x["host"]:+.2f}% | '
                  f'{x["new_p95"]:+.2f}% | {x["gained"]} | {x["lost"]} | {each} |')
        if name=="reused" and "heldout" in out:
            print()


if __name__=="__main__":
    root,last=Path(sys.argv[1]),int(sys.argv[2])
    assert 71<=last<=74
    out=check_inputs(root,last)
    out["reused"]=study(root,range(71,min(72,last)+1))
    if last>=73:
        out["heldout"]=study(root,range(73,last+1))
    if "--table" in sys.argv:
        show(out)
    else:
        print(json.dumps(out,indent=2))
