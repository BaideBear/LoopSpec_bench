"""Post-hoc per-user stability. Never count repeat measurements as new histories."""
from pathlib import Path
from statistics import mean,median
import json
import sys

from audit_rotation import p95


def read(root,n):
    stems=[f"traffic{n}","confirm01" if n==86 else "confirm02"]
    hits=[]
    for stem in stems:
        d=json.loads((root/(stem+"_audit.json")).read_text())
        for rep in (0,1):
            hits.append({x["arm"]:x for x in d["samples"] if x["rep"]==rep})
    return hits


def calc(root):
    out={}
    for arm in ("pool","guard"):
        rows=[]
        groups=[]
        for n in (86,87):
            runs=read(root,n)
            for h,g in enumerate(runs):
                a,b=g[arm],g["rank9"]
                def summary(x):
                    first=[ts[0] for ts in x["times"]]
                    return dict(first=mean(first),median=median(first),p95=p95(first),
                                final=mean(ts[-1] for ts in x["times"]),end95=x["p95"],
                                late=sum(t>500 for t in first),resident=x["resident"])
                groups.append(dict(batch=n,order=h,left=summary(a),right=summary(b)))
            for i in range(40):
                pairs=[(g[arm],g["rank9"]) for g in runs]
                rows.append(dict(batch=n,user=8+i,
                    first=[b["times"][i][0]-a["times"][i][0] for a,b in pairs],
                    end=[b["times"][i][-1]-a["times"][i][-1] for a,b in pairs],
                    hits=[int(i+8 in a["passed"])-int(i+8 in b["passed"]) for a,b in pairs]))
        assert len(rows)==80
        summary={}
        for key,tol in (("first",50),("end",250),("hits",.5)):
            summary[key]=dict(threshold=tol,
               wins=sum(min(r[key])>tol for r in rows),
               losses=sum(max(r[key])< -tol for r in rows),
               reversals=sum(min(r[key])< -tol and max(r[key])>tol for r in rows),
               mean=mean(mean(r[key]) for r in rows),median=median(mean(r[key]) for r in rows))
        for key in ("first","median","p95","final","end95","late","resident"):
            x,y=([g[s][key] for g in groups] for s in ("left","right"))
            summary["run_"+key]=dict(left=mean(x),right=mean(y),
                                      lower=sum(a<b for a,b in zip(x,y,strict=True)),
                                      higher=sum(a>b for a,b in zip(x,y,strict=True)))
        out[arm]=dict(summary=summary,pairs=groups,records=rows)
    return out


if __name__=="__main__":
    data=calc(Path(sys.argv[1]))
    if "--table" in sys.argv:
        print("| 对 rank9 | 指标 | 四次均改善 | 四次均退化 | 正反都出现 | 每人四次平均差的中位数 |")
        print("|---|---|---:|---:|---:|---:|")
        for k,x in data.items():
            for tag,name in (("first","首项 50 ms"),("end","完成 250 ms"),("hits","前缀达标")):
                z=x["summary"][tag]
                print(f'| {k} | {name} | {z["wins"]} | {z["losses"]} | {z["reversals"]} | {z["median"]:+.1f} |')
        print()
        print("| 对 rank9 | 每轮指标 | 方案均值 | rank9 均值 | 较低 / 较高轮数 |")
        print("|---|---|---:|---:|---:|")
        for k,x in data.items():
            for tag,name in (("first","首项平均"),("median","首项中位"),("p95","首项 P95"),("final","完成平均"),
                             ("end95","完成 P95"),("late","首项超时人数"),("resident","原有完成")):
                z=x["summary"]["run_"+tag]
                print(f'| {k} | {name} | {z["left"]:.2f} | {z["right"]:.2f} | {z["lower"]} / {z["higher"]} |')
    else:
        print(json.dumps(data,indent=2))
