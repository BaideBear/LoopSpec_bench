"""Post-hoc sensitivity only. Every deadline reuses exactly the measured clocks."""
from pathlib import Path
import json
import sys
from audit_mapped import ARMS

FIRST=(300,400,500,600,750,1000,1250)
SLOPE=(50,75,100,125,150,200)
COMPARE=("slots","flat","copy","preload","late","rename","reserve")


def grid(root):
    report=json.loads((root/"mapped_report.json").read_text())["new"]
    assert report["batches"]==[83,84]
    points=[]
    for first in FIRST:
        for step in SLOPE:
            arm={}
            for name in ARMS:
                items=report["samples"][name]
                cells=[]
                for x in items:
                    passing=[8+j for j,ts in enumerate(x["times"])
                             if all(t<=first+i*step for i,t in enumerate(ts))]
                    if (first,step)==(500,100):
                        assert passing==[j for j in x["passed"] if j>=8]
                    cells.append(dict(seed=x["batch"],rep=x["rep"],ms=x["ms"],passed=passing))
                total=sum(len(x["passed"]) for x in cells)
                arm[name]=dict(count=total,rate=1000*total/sum(x["ms"] for x in cells),cells=cells)
            points.append(dict(first=first,step=step,arms=arm))
    counts={}
    for k in COMPARE:
        pairs=[(p["arms"]["relay"],p["arms"][k]) for p in points]
        diff=[l["count"]-r["count"] for l,r in pairs]
        def totals(x,batch):
            rows=[q for q in x["cells"] if q["seed"]==batch]
            return sum(len(q["passed"]) for q in rows)/sum(q["ms"] for q in rows)
        counts[k]=dict(rate_wins=sum(l["rate"]>r["rate"] for l,r in pairs),
                       both=sum(all(totals(l,n)>totals(r,n) for n in (83,84)) for l,r in pairs),
                       more=sum(d>0 for d in diff),less=sum(d<0 for d in diff),equal=diff.count(0),
                       best=max(diff),worst=min(diff))
    return dict(first=FIRST,slope=SLOPE,results=counts,points=points)


if __name__=="__main__":
    data=grid(Path(sys.argv[1]))
    if "--table" in sys.argv:
        print("| relay 对照 | 每秒达标胜出 | 两批都胜出 | 达标人数多 / 平 / 少 | 最小至最大净变化 |")
        print("|---|---:|---:|---:|---:|")
        for name,z in data["results"].items():
            print(f'| {name} | {z["rate_wins"]}/42 | {z["both"]}/42 | '
                  f'{z["more"]} / {z["equal"]} / {z["less"]} | {z["worst"]:+d} 至 {z["best"]:+d} |')
    else:
        print(json.dumps(data,indent=2))
