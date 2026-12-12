"""Necessary timing conditions for reusing a single executable final band.

Diagnostic on recorded spare schedules. No new transfer, execution or dispatch
is claimed. Do not use observed second-token times in the online scheduler.
"""
from collections import Counter
from pathlib import Path
import json
import sys

from band import PRIMARY,BASE
from band_publication import run as check_publication
from continuation_report import metric


def inspect(d,r):
    stages=[]
    ticks=[]
    entry={}
    for now,changes,_,_,masks,rows,end in r["events"]:
        for _,j,op in changes:
            if op!="select":
                entry[j]=now
            if op=="promote" and r["times"][j][0]<=now:
                stages.append((j,r["times"][j][0],now))
        if rows:
            ticks.append((now,end,32-sum(k for _,_,k in rows)))
    assert len(stages)==r["stats"].get("early",0)
    assert len(entry)==len(r["times"])-8
    loan=next(x for x in d["runs"] if x["arm"]==BASE[1] and x["rep"]==r["rep"])
    counts=Counter()
    records=[]
    copy=d["cfg"]["copy_ms"]*34/132
    for j,at in enumerate(d["arrivals"]):
        if j<8:
            continue
        times=r["times"][j]
        assert at<=entry[j]
        score=metric(times,at)
        before=metric(loan["times"][j],at)
        if score["passed"]:
            continue
        counts["miss"]+=1
        assert score["late_first"] and not score["late12"] and not score["late_rest"]
        left=max(at,times[1]-750)
        right=at+500
        deep=d["initial"][j][0]==3
        # All later deliveries remain fixed. This interval is both necessary
        # and sufficient for the timing constraint on the first delivery alone.
        feasible=left<=right
        counts["missed_but_loan_pass"]+=before["passed"]
        counts["initial_r24"]+=deep
        counts["possible_time_only"]+=feasible
        counts["r24_time_only"]+=deep and feasible
        choices=[]
        if deep:
            for owner,first,until in stages:
                # Optimistically assume free disposal of the previous tail.
                # New transfer begins on a decision after both prerequisites.
                start=next((a for a,_,_ in ticks if a>=max(first,at)),None)
                if start is None:
                    continue
                for a,b,free in ticks:
                    if free and start+copy<=a and b<=min(right,until,entry[j]):
                        choices.append(dict(previous=owner,copy_start=start,compute_start=a,
                                            visible=b,second_gap=times[1]-b,both=b>=left))
        both=any(v["both"] for v in choices)
        counts["in_buffer_first"]+=bool(choices)
        counts["in_buffer_both"]+=both
        counts["loan_only_r24"]+=deep and before["passed"]
        counts["loan_only_both"]+=both and before["passed"]
        counts["loan_only_needs_second"]+=before["passed"] and not feasible
        records.append(dict(j=j,depth=8*d["initial"][j][0],loan_passed=before["passed"],
                            first=score["first"],second=score["second"],
                            required_second_gain=max(0,score["second"]-1250),
                            first_window=[left-at,right-at] if feasible else None,choices=choices))
    return dict(rep=r["rep"],counts=counts,misses=records)


def analyze(root):
    pub=check_publication(root,48)
    assert pub==json.loads((root/"band_publication.json").read_text())
    trials={}
    total=Counter()
    for n in [47,48]:
        key=f"traffic{n}"
        d=json.loads((root/(key+".json")).read_text())
        rows=[inspect(d,r) for r in d["runs"] if r["arm"]==PRIMARY]
        assert len(rows)==2
        trials[key]=rows
        for row in rows:
            total.update(row["counts"])
    assert total["miss"]+pub["total"]["actual"]==96
    return dict(total=total,cases=trials)


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
