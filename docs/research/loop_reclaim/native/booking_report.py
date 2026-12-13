"""Visible timing, forecast misses, age protection, gains and displaced users."""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import sys
from booking import ARMS
from chain_report import study,show

PAIRS=(("joint","limited"),("joint","slots"),("joint","one"),("joint","individual"),
       ("joint","nearest"),("joint","eager"),("limited","slots"),("slots","one"),
       ("nearest","slots"),("eager","slots"))


def analyze(root,numbers):
    out=study(root,numbers,ARMS,PAIRS)
    for name,v in out["summary"].items():
        v["forecast"]=Counter()
    for n in numbers:
        d=json.loads((root/f"traffic{n}.json").read_text())
        a=json.loads((root/f"traffic{n}_audit.json").read_text())
        for r in d["runs"]:
            k=r["arm"]
            u,=[x for x in out["samples"] if (x["arm"],x["batch"],x["rep"])==(k,n,r["rep"])]
            v=a["arms"][k][r["rep"]]
            counts=out["summary"][k]["forecast"]
            ts=[end-now for now,_,_,_,_,rows,end in r["events"] if rows]
            u["long"]=max(ts)>2*median(ts)
            u["max_ms"]=max(ts)
            counts["long"]+=u["long"]
            actual={j:t for t,ops,*_ in r["events"] for i,j,_ in ops if i<8}
            assert sorted(actual)==list(range(8,48))
            u["admissions"]=[actual[j] for j in range(8,48)]
            ages=[actual[j]-d["arrivals"][j] for j in range(8,48)]
            counts["aged"]+=sum(t>=1250 for t in ages)
            counts["max_age"]=max(counts["max_age"],max(ages))
            u["checked_plans"]=[]
            for plan in r.get("plans",[]):
                j=plan["job"]
                size=plan["count"]
                x=v["detail"][str(j)]
                entry=actual[j]
                assert entry==x["full"]
                passed=j in v["passed"]
                counts[size]+=1
                counts["predicted_extra"]+=plan["after"]>plan["before"]
                counts["complete"]+=x["early"]==size
                counts["on_schedule"]+=entry<=plan["latest"]
                counts["passed"]+=passed
                counts["multi_ok"]+=passed and size>1
                counts["multi_done"]+=x["early"]>1
                u["checked_plans"].append(dict(**plan,actual=entry,early=x["early"],passed=passed))
    for left,right in PAIRS:
        z=out["contrasts"][left+" vs "+right]
        turns=[]
        delta=[]
        pushed=[]
        for row in z["runs"]:
            src,dst=[next(u for u in out["samples"] if (u["arm"],u["batch"],u["rep"])==
                          (k,row["batch"],row["rep"])) for k in (left,right)]
            if not src["long"] and not dst["long"]:
                turns.append(row["rate"])
            entry=[x-y for x,y in zip(src["admissions"],dst["admissions"],strict=True)]
            row.update(entry_ms=entry)
            delta.extend(entry)
            pushed.extend(row["last_ms"])
        z.update(entries_250_later=sum(x>250 for x in delta),entries_250_earlier=sum(x< -250 for x in delta),
                 finish_250_later=sum(x>250 for x in pushed),finish_250_earlier=sum(x< -250 for x in pushed),
                 worst_entry=max(delta),max_finish_delay=max(pushed),without_long=turns)
    return out


def read(root,last):
    assert 78<=last<=80
    seen=set()
    questions=set()
    for n in ("sweep01","sweep02",*(f"traffic{j:02}" for j in range(1,78))):
        d=json.loads((root/(n+".json")).read_text())
        seen.update(d["inputs"])
        questions.update(d["ids"])
    overlap={}
    for n in range(78,last+1):
        d=json.loads((root/f"traffic{n}.json").read_text())
        assert d["cfg"]==dict(seed={78:140,79:141,80:142}[n],cap=8,initial=8,hot=2,
            pattern="fast",length=1024,backed=True,tick_ms=40.,copy_ms=200/3,n=24,warm=12,
            horizon_ms=4000,stagger=True,committed=10)
        if n==78:
            old=json.loads((root/"traffic77.json").read_text())
            for key in ("cfg","inputs","origins","ids","initial","pre_drop","work","base",
                        "reference","arrivals","committed_only","stops","model","cohort","device"):
                assert d[key]==old[key],key
        else:
            assert not seen.intersection(d["inputs"])
        overlap[n]=len(questions.intersection(d["ids"]))
        questions.update(d["ids"])
        seen.update(d["inputs"])
    out=dict(histories_including_micro=len(seen),prior_question_ids=overlap,
             dev=analyze(root,[78]))
    if last>78:
        out["new"]=analyze(root,range(79,last+1))
    return out



def details(out):
    for tag,label in (("dev","开发"),("new","留出")):
        if tag not in out:
            continue
        print(f"## {label}输入的预计与实际恢复")
        print()
        print("| 方法 | 计划 1 / 2 / 3 项 | 预计新增 | 暂存完成计划 | 提前多项 | 及时入场估计成立 | 所选全程达标 | 多项计划全程达标 | 入场等候至少 1250 ms | 最长等候 ms | 含长步轮数 |")
        print("|---|"+"---:|"*10)
        for k,s in out[tag]["summary"].items():
            q=s["forecast"]
            counts=" / ".join(str(q[i]) for i in (1,2,3))
            vals=[str(q[name]) for name in ("predicted_extra","complete","multi_done","on_schedule","passed","multi_ok")]
            if k=="one":
                counts="—"
                vals=["—"]*6
            values=[k,counts,*vals,str(q["aged"]),str(round(q["max_age"])),str(q["long"])]
            print("| "+" | ".join(values)+" |")
        print()
        print("| 配对 | 入场提前 / 推迟超过 250 ms | 完成提前 / 推迟超过 250 ms | 最大入场推迟 ms | 最大完成推迟 ms | 无长步配对的每秒达标变化 |")
        print("|---|"+"---:|"*5)
        for k,x in out[tag]["contrasts"].items():
            clean=" / ".join(f"{r:+.1f}%" for r in x["without_long"]) or "—"
            print(f'| {k} | {x["entries_250_earlier"]} / {x["entries_250_later"]} | '
                  f'{x["finish_250_earlier"]} / {x["finish_250_later"]} | '
                  f'{x["worst_entry"]:.1f} | {x["max_finish_delay"]:.1f} | {clean} |')
        if tag=="dev" and "new" in out:
            print()


if __name__=="__main__":
    out=read(Path(sys.argv[1]),int(sys.argv[2]))
    if "--table" in sys.argv:
        show(out)
        print()
        details(out)
    else:
        print(json.dumps(out,indent=2))
