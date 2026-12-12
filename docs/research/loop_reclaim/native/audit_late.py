"""Full stream timing, including the possibility of moving a gap downstream."""
import json
from pathlib import Path
from statistics import mean
import sys
from audit_stream import audit
from document_prior import proposal


def summarize(data,run,hold=0):
    times=[row[:] for row in run["times"]]
    if hold:
        for row in times:
            row[0]=min(row[0]+hold,row[1])
    a=data["schedules"][run["pattern"]]
    delay=[[t-v for t in row] for row,v in zip(times,a,strict=True)]
    gaps=[[b-a for a,b in zip(row,row[1:])] for row in times]
    summary={f"time_{idx+1}":mean(t[idx] for t in delay) for idx in (0,1,2,3)}
    summary.update(finish=mean(t[-1] for t in delay),first_gap=mean(g[0] for g in gaps),
                   second_gap=mean(g[1] for g in gaps),max_first=max(t[0] for t in delay),
                   max_gap=max(max(g) for g in gaps),first_ok=sum(g[0]<=100 for g in gaps),
                   second_ok=sum(g[1]<=100 for g in gaps),all_ok=sum(max(g)<=100 for g in gaps),
                   later_ok=sum(max(g[1:])<=100 for g in gaps),
                   post_stalls=sum(sum(x>100 for x in g[1:]) for g in gaps))
    for ttft in (500,1000,2000):
        for gap in (100,150,250):
            summary[f"n_{ttft}_{gap}"]=sum(t[0]<=ttft and max(g)<=gap for t,g in zip(delay,gaps))
    # A fixed deadline line anchored at planned arrival. Holding the first
    # token can never improve this value, unlike a maximum adjacent gap.
    for period in (100,150,250):
        required=[max(t-i*period for i,t in enumerate(seq)) for seq in delay]
        summary[f"required_{period}"]=mean(required)
        for start in (500,1000,2000):
            summary[f"prefix_{start}_{period}"]=sum(v<=start for v in required)
    for key in ("forecast_hits","early_tried","early_kept","decode_loans","prompt_loans","free_rows","previews"):
        summary[key]=run["stats"].get(key,0)
    return summary


def compare(path):
    audit(path)
    d=json.loads(path.read_text())
    guesses=proposal("private",d["ids"],d["model"])
    assert json.loads(json.dumps(guesses))==d["calibration"]
    result={}
    for pat in d["schedules"]:
        arms={}
        for method in [*d["policies"],"hold20"]:
            control=method=="hold20"
            matches=[r for r in d["runs"] if r["policy"]==("shortest" if control else method)
                     and r["pattern"]==pat]
            assert len(matches)==d["repeats"]
            metrics=[summarize(d,r,20 if control else 0) for r in matches]
            arms[method]={k:round(mean(x[k] for x in metrics),3) for k in metrics[0]}
            arms[method]["individual_all_ok"]=[x["all_ok"] for x in metrics]
        result[pat]=arms
    return result


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))
