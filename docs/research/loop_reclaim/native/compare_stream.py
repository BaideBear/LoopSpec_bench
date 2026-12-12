"""Paired changes on matched prompts, with two timing orders per arm."""
import json
import sys
from pathlib import Path
from statistics import mean, median
from audit_stream import audit


def compare(path):
    d=json.loads(path.read_text())
    result=audit(path)
    assert d["repeats"]==2
    report={}
    for pattern,arms in result["means"].items():
        target=arms["shortest"]
        rows={(r["policy"],r["rep"]):r for r in d["runs"] if r["pattern"]==pattern}
        table={}
        for method,base in arms.items():
            if method=="shortest":
                continue
            table[method]=dict(reduction={k:round(100*(1-target[k]/base[k]),2)
                 for k in ("ttft","first95","finish","finish95","ms","worst95")})
            for metric,col in (("first",0),("finish",-1)):
                changes=[]
                for i in range(d["requests"]):
                    changes.append([rows[method,rep]["times"][i][col]-
                                    rows["shortest",rep]["times"][i][col] for rep in range(2)])
                def describe(indices):
                    avgs=[mean(changes[i]) for i in indices]
                    return dict(n=len(avgs),mean=round(mean(avgs),2),median=round(median(avgs),2),
                                earliest=round(max(avgs),2),latest=round(min(avgs),2),
                                consistently_earlier=sum(min(changes[i])>5 for i in indices),
                                consistently_later=sum(max(changes[i])< -5 for i in indices))
                groups=dict(all=list(range(d["requests"])),
                        cold=[i for i,x in enumerate(d["prefix"]) if not x],
                        partial=[i for i,x in enumerate(d["prefix"]) if x])
                table[method][metric]={g:describe(idx) for g,idx in groups.items() if idx}
        report[pattern]=table
    return report


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))
