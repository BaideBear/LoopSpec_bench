"""Compare primary trials with separate four-arm controls at fixed seeds."""
from pathlib import Path
import json
import sys


def calc(root):
    out={}
    for stems in (("traffic86","traffic87"),("confirm01","confirm02")):
        cases=[]
        for stem in stems:
            audit=json.loads((root/(stem+"_audit.json")).read_text())
            raw=json.loads((root/(stem+".json")).read_text())
            assert audit["outputs"]==audit["runs"]*sum(raw["work"])
            for rep in (0,1):
                cases.append(dict(stem=stem,rep=rep,outputs=sum(raw["work"]),
                                   rows={x["arm"]:x for x in audit["samples"] if x["rep"]==rep}))
        for left in ("pool","guard"):
            for right in ("nine","rank9"):
                def totals(name):
                    samples=[x["rows"][name] for x in cases]
                    ms=sum(x["ms"] for x in samples)
                    hits=sum(len(x["passed"]) for x in samples)
                    return dict(rate=1000*hits/ms,hits=hits,tps=1000*sum(x["outputs"] for x in cases)/ms,
                                p95=sum(x["p95"] for x in samples)/len(samples),
                                first=sum(x["first"] for x in samples)/len(samples),
                                resident=sum(x["resident"] for x in samples)/len(samples),
                                upload=sum(x["uploads"] for x in samples)/len(samples)/1e9)
                a,b=totals(left),totals(right)
                deltas=[]
                for x in cases:
                    l,r=x["rows"][left],x["rows"][right]
                    deltas.append(dict(stem=x["stem"],rep=x["rep"],long=l["long"] or r["long"],
                            percent=100*(len(l["passed"])*r["ms"]/(len(r["passed"])*l["ms"])-1)))
                out[stems[0]+" "+left+" vs "+right]=dict(left=a,right=b,arms=deltas,
                  change={k:100*(a[k]/b[k]-1) for k in ("rate","tps","p95","first","resident","upload")})
    return out


if __name__=="__main__":
    d=calc(Path(sys.argv[1]))
    if "--table" in sys.argv:
        print("| 实验 | 配对 | 达标次数 | 每秒达标 | 各次变化 | 每秒输出 | 首项 | 完成 P95 | 常驻完成 | 上传 |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pair,x in d.items():
            stem,names=pair.split(" ",1)
            tag="原序" if stem=="traffic86" else "短序"
            diffs=" / ".join(f'{r["percent"]:+.1f}%'+("*" if r["long"] else "") for r in x["arms"])
            right=" | ".join(f'{x["change"][k]:+.2f}%' for k in ("tps","first","p95","resident","upload"))
            print(f'| {tag} | {names} | {x["left"]["hits"]} / {x["right"]["hits"]} | '
                  f'{x["change"]["rate"]:+.2f}% | {diffs} | {right} |')
    else:
        print(json.dumps(d,indent=2))
