"""Readmission validation for a longer arrival sequence. n33 CPU only."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
from audit_band import audit
from band_tables import headers,row,short
from continuation_report import metric
from holdout_report import cohort
from issue_report import collect,MAIN,BASE

ARMS=(*BASE,"prefetch","ticket",MAIN)


def ingest(root,n,reference,seen,known):
    path=root/f"traffic{n}.json"
    d=json.loads(path.read_bytes())
    c=d["cfg"]
    assert c==dict(seed=n+66,cap=8,initial=8,hot=2,pattern="fast",length=1024,backed=True,
                   tick_ms=40.,copy_ms=200/3,n=24,warm=12,horizon_ms=4000,stagger=True,committed=10)
    assert d["arms"]==list(ARMS) and d["repeats"]==2
    for key in ("model","cohort","device","torch","triton"):
        assert reference[key]==d[key]
    src=dict(d["sources"])
    assert src.pop("horizon.py")==json.loads((root/"traffic45.json").read_text())["sources"]["horizon.py"]
    assert src==reference["sources"]
    assert d["allocation"]["banks"]==6
    assert len(set(d["inputs"]))==len(set(d["ids"]))==48
    overlap=dict(history=len(seen.intersection(d["inputs"])),query=len(known.intersection(d["ids"])))
    seen.update(d["inputs"])
    known.update(d["ids"])
    a=audit(path)
    assert a==json.loads((root/f"traffic{n}_audit.json").read_text())
    return (d,a,sha256(path.read_bytes()).hexdigest()),overlap


def augmented(group):
    result=collect(group,ARMS[:-1])
    for name,arm in result["arms"].items():
        counts=Counter()
        classes={}
        per=[]
        for n,(d,a,_) in group.items():
            for r in d["runs"]:
                if r["arm"]!=name:
                    continue
                v=a["arms"][name][r["rep"]]
                assert v["middle"]==sum(v["times"][16:40])
                per.append(dict(batch=n,rep=r["rep"],passed=v["passed"],seconds=v["ms"]/1000,
                                middle=v["middle"],span=v["span"],max_step=v["max_step"]))
                counts.update(span=v["span"],middle=v["middle"],long=v["over1250"],
                              all_tokens=sum(d["work"]),milliseconds=v["ms"])
                for j in range(8,48):
                    m=metric(r["times"][j],d["arrivals"][j])
                    tag=cohort(d,j)
                    classes.setdefault(tag,Counter()).update(total=1,passed=m["passed"])
                    if j in v["advanced"]:
                        counts.update(early=1,early_met=m["passed"],early_second_late=m["late12"])
        arm.update(extra=counts,groups=classes,middle_rate=1000*counts["middle"]/counts["span"],
                   tokens_s=1000*counts["all_tokens"]/counts["milliseconds"],per=per)
    trial=result["arms"][MAIN]
    for key,summary in result["pairs"].items():
        control=result["arms"][key]
        for attr in ("middle_rate","tokens_s"):
            summary["delta"][attr]=100*(trial[attr]/control[attr]-1) if control[attr] else None
        changes=Counter()
        for p in summary["details"]:
            for c in p["changed"]:
                outcome=c["kind"]
                j=c["id"]
                who="resident" if j<8 else "advanced" if c["early"] else "other"
                changes[who+"_"+outcome]+=1
                if 16<=j<40:
                    changes["middle_"+outcome]+=1
        assert (changes["middle_won"]-changes["middle_lost"]==
                trial["extra"]["middle"]-control["extra"]["middle"])
        summary["split"]=changes
    return result


def report(root,last):
    assert last in (61,62)
    seen=set()
    known=set()
    for n in range(1,61):
        ref=json.loads((root/f"traffic{n:02}.json").read_bytes())
        seen.update(ref["inputs"])
        known.update(ref["ids"])
    assert len(seen)==480
    overlap={}
    batches={}
    parts={}
    for n in range(61,last+1):
        batches[n],overlap[n]=ingest(root,n,ref,seen,known)
        parts[n]=augmented({n:batches[n]})
    return dict(overlap=overlap,histories=len(seen),cases=parts,pooled=augmented(batches))

def table(d):
    out=["# 40 条新会话持续到达的实测","",
         "[实验登记与解释](issue_horizon.md) · [逐请求对照](issue_horizon_report.json) · [复算程序](issue_horizon_report.py)","",
         "每轮 48 条会话，8 条原有，40 条新到。首项至多等 500 ms，后续任一间隔至多 750 ms。"
         "每秒达标按总排空秒数计算，输出每秒为计时内确认 token 数除以同一分母。"
         "中间组仅计新到中的第 9–32 条，分母从第 8 条到第 32 条的到达时刻。时间单位为 ms，传输为每轮 GB。",""]
    for n,s in [*d["cases"].items(),("合并",d["pooled"])]:
        if n=="合并":
            if len(d["cases"])==1:
                continue
            out+=["## 合并",""]
        else:
            q=d["overlap"][n]
            out+=[f"## [第 {n} 批](traffic{n}.json) · [核验](traffic{n}_audit.json)","",
                  f'种子 {n+66}。48 份历史中完整输入重合 {q["history"]} 份，题号重合 {q["query"]} 个。'
                  f'共 {s["cases"][n]["outputs"]} 个计时内输出。',""]
        out+=headers("策略 全程达标 每秒达标 输出每秒 中间组达标 中间组每秒达标 新到达标 主机传输 设备内交接".split())
        for name,a in s["arms"].items():
            out.append(row(short(name),"、".join(map(str,a["counts"])),f'{a["rate"]:.3f}',f'{a["tokens_s"]:.1f}',
                       "、".join(str(x["middle"]) for x in a["per"]),f'{a["middle_rate"]:.3f}',a["new_passed"],
                       *(f'{a[k]/1e9:.2f}' for k in ("host_bytes","d2d_bytes"))))
        out+=["",*headers("策略 原有完成 保护流完成 新到首项 新到第二项 新到P95完成 首项超1250ms 仅已确认达标 暂存达标 最长计算步".split())]
        for name,a in s["arms"].items():
            x=a["extra"]
            q=a["groups"]["committed"]
            out.append(row(short(name),*(round(a[k]) for k in ("old_finish","hot_finish","new_first","new_second","new_p95")),
                           x["long"],f'{q["passed"]}/{q["total"]}',
                           f'{x["early_met"]}/{x["early"]}' if x["early"] else "—",round(a["max_step"])))
        out+=["","相对各行对照，joint_fifo 的得失按请求和轮次配对。","",
              *headers("对照 每秒达标 中间组每秒达标 输出每秒 主机传输 得/失 离门槛至少25ms 暂存得/失 其余新到得/失".split())]
        for k,p in s["pairs"].items():
            def outcome(counts,key):
                return " / ".join(str(counts.get(key+x,0)) for x in ("won","lost"))
            out.append(row(short(k),*(f'{p["delta"][j]:+.2f}%' if p["delta"][j] is not None else "—"
                           for j in ("rate","middle_rate","tokens_s","host_bytes")),
                           outcome(p["counts"],""),outcome(p["counts"],"far_"),
                           outcome(p["split"],"advanced_"),outcome(p["split"],"other_")))
        out+=["","仅已确认和暂存达标是该组达标次数 / 被观察次数。原有完成只计未保护的六条会话。"
             "暂存得失只计 joint_fifo 中实际由暂存区交付首项者。观察次数含正反顺序计时。",""]
    return "\n".join(out)


if __name__=="__main__":
    root=Path(sys.argv[1])
    doc=report(root,int(sys.argv[2]))
    if sys.argv[3:]==["--table"]:
        assert json.loads(json.dumps(doc))==json.loads((root/"issue_horizon_report.json").read_text())
        print(table(doc),end="")
    else:
        assert len(sys.argv)==3
        print(json.dumps(doc,indent=2))
