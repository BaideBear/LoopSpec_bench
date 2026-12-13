"""Paired sensitivity and which users actually gained. n33 CPU."""
from collections import Counter
from pathlib import Path
from statistics import median
import json
import sys

from split_report import PAIRS,ARMS


def collect(root,n):
    d=json.loads((root/f"traffic{n}.json").read_text())
    audit=json.loads((root/f"traffic{n}_audit.json").read_text())
    samples=[]
    for rep in range(2):
        row=dict(batch=n,rep=rep)
        for r in d["runs"]:
            if r["rep"]!=rep:
                continue
            k=r["arm"]
            v=audit["arms"][k][rep]
            ticks=[b-a for a,*_,rows,b in r["events"] if rows]
            assert v["max_tick"]==max(ticks)
            order=[j for _,cs,*_ in r["events"] for i,j,act in cs if i<8]
            assert sorted(order)==list(range(8,48))
            advanced=[j for _,j,action in r["decisions"] if action=="verify"] if k=="joint_fifo" else [
                int(j) for j,x in v["detail"].items() if x["early"]]
            multi=[int(j) for j,x in v["detail"].items() if x["early"]>=2]
            row[k]=dict(median=median(ticks),peak=max(ticks),step=ticks.index(max(ticks)),ms=r["ms"],
                        passed=v["passed"],order=order,advanced=advanced,multi=multi,
                        gaps=v["gaps"],tokens=sum(d["work"]),host=v["host"])
        samples.append(row)
    return samples


def summary(rows,k):
    sec=sum(r[k]["ms"] for r in rows)/1000
    return dict(rate=sum(len(r[k]["passed"]) for r in rows)/sec,
                gaps=sum(len(r[k]["gaps"]) for r in rows)/sec,
                tps=sum(r[k]["tokens"] for r in rows)/sec,
                host=sum(r[k]["host"] for r in rows)/len(rows))


def analyze(root,last):
    rows=sum((collect(root,n) for n in range(69,last+1)),[])
    pairs={}
    for left,right in (*PAIRS,("lead_guarded","guarded_first"),("predict_guarded","guarded_first")):
        result={}
        for factor in (0,2,3):
            kept=[r for r in rows if not factor or all(r[k]["peak"]<=factor*r[k]["median"] for k in (left,right))]
            if not kept:
                continue
            x,y=summary(kept,left),summary(kept,right)
            effect={k:100*(x[k]/y[k]-1) for k in x}
            users=Counter()
            for r in kept:
                a,b=r[left],r[right]
                gained=set(a["passed"])-set(b["passed"])
                lost=set(b["passed"])-set(a["passed"])
                users.update(gain=len(gained),loss=len(lost),
                    gain_early=len(gained.intersection(a["advanced"])),
                    loss_early=len(lost.intersection(a["advanced"])),
                    gain_multi=len(gained.intersection(a["multi"])),
                    loss_multi=len(lost.intersection(a["multi"])),
                    same_order=int(a["order"]==b["order"]),
                    same_early=int(a["advanced"]==b["advanced"]))
            result[str(factor)]=dict(keep=[[r["batch"],r["rep"]] for r in kept],pct=effect,**users)
        pairs[left+" vs "+right]=result
    alerts=[dict(batch=r["batch"],rep=r["rep"],arm=k,peak=r[k]["peak"],median=r[k]["median"],
                 step=r[k]["step"]) for r in rows for k in ARMS if r[k]["peak"]>2*r[k]["median"]]
    return dict(alerts=alerts,pairs=pairs,records=rows)


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
