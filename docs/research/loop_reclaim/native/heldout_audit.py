"""Threshold sensitivity and paired request outcomes after selecting quanta."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import json
import sys

from audit_traffic import audit
from continuation_report import metric
from fairness_report import build,plan


def paired(d,plan_data):
    base=plan_data["baseline"]
    target=plan_data["selected"]["sany+cap"]
    candidates=[target,plan_data["selected"]["sany"]]
    assert d["arms"]==plan(plan_data["selected"])
    old=range(d["cfg"]["hot"],d["cfg"]["initial"])
    incoming=range(d["cfg"]["initial"],len(d["inputs"]))
    trials={}
    rates={}
    for name in d["arms"]:
        rows=sorted((r for r in d["runs"] if r["arm"]==name),key=lambda r:r["rep"])
        ts=[[metric(t,a) for t,a in zip(row["times"],d["arrivals"],strict=True)] for row in rows]
        ms=sum(r["ms"] for r in rows)
        trials[name]=[{k:mean(r[k] for r in pairs) for k in pairs[0]}
                      for pairs in zip(*ts,strict=True)]
        rates[name]={(f,g):sum(x["first"]<=f and x["worst"]<=g for batch in ts for x in batch)*1000/ms
                     for f,g in product(range(400,601,50),range(500,1001,25))}
    result={}
    for name in candidates:
        wins=Counter()
        best=Counter()
        chosen={}
        for key,val in rates[name].items():
            benchmark=max((arm for arm in d["arms"] if arm!=name),key=lambda arm:rates[arm][key])
            best[benchmark]+=1
            for tag,control in (("tuned",base),("envelope",benchmark)):
                diff=val-rates[control][key]
                wins[tag+("_tie" if abs(diff)<1e-9 else "_win" if diff>0 else "_loss")]+=1
            if key==(500,750):
                chosen=dict(primary=round(val,5),best=benchmark,rate=round(rates[benchmark][key],5))
        pairs={}
        for group,ids in (("old",old),("incoming",incoming)):
            pairs[group]={}
            for key in ("first","second","mean_token","finish","worst"):
                diff=[trials[name][i][key]-trials[base][i][key] for i in ids]
                pairs[group][key]=dict(earlier=sum(x<0 for x in diff),delta_ms=round(mean(diff),4),
                                       largest_delay_ms=round(max(diff),4))
        result[name]=dict(versus_baseline=pairs,grid=wins,alternative_count=best,primary=chosen)
    return result


def run(root,last):
    assert 19<=last<=22
    calibration=build(root,18)
    selected=json.loads((root/"fairness_report.json").read_text())
    for key in ("baseline","test_arms","selected","tune"):
        assert calibration[key]==selected[key]
    out={}
    for i in range(19,last+1):
        path=root/f"traffic{i}.json"
        d=json.loads(path.read_text())
        assert audit(path)==json.loads((root/f"traffic{i}_audit.json").read_text())
        out[path.stem]=paired(d,calibration)
    return dict(baseline=calibration["baseline"],cases=out)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
