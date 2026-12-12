"""Compare the same restoration policies across independently seeded cohorts."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from summarize_rotation import run


def orders(d,arm):
    same=Counter()
    for row in d["runs"]:
        if row["arm"]!=arm:
            continue
        for _,changes,seq in row["switches"]:
            for i,*_,depths in changes:
                bands=[b for slot,b in seq if slot==i]
                assert len(bands)==4
                same["all"]+=1
                same["descending"]+=int(bands==[3,2,1,0])
                same["head2"]+=int(bands==[3,2,0,1])
                same["first_deep"]+=int(bands[0]==3)
                same["first_two_deep"]+=int(bands[:2]==[3,2])
    assert same["all"]==d["m"]*2*d["rounds"]*d["repeats"]
    return dict(same)


def assess(paths):
    data=run(paths)
    # Cohorts are the unit for aggregating gains. Paired order repetitions
    # are used to flag configuration changes, not as independent prompts.
    assert len(paths)==len({c["seed"] for c in data["cases"].values()})
    assert data["unique_histories"]==sum(c["m"]+c["n"] for c in data["cases"].values())
    report={}
    for opening in ("one","paced"):
        target="chain/path/"+opening
        control="chain/page/"+opening
        fields=["mean1","turn2","turn4","ms","mean_finish","hot_finish",
                "rot_pause","worst_pause","wire"]
        gains=defaultdict(list)
        paired=defaultdict(list)
        grid=defaultdict(list)
        cases={}
        for path in paths:
            c=data["cases"][path.stem]
            a,b=c["means"][target],c["means"][control]
            diff=c["matched_reduction_pct"][target+" vs "+control]
            assert diff["wire"]["paired"]==[0]*len(diff["wire"]["paired"])
            assert c["rounds"]==2 and c["q"]==8
            for k in fields:
                gains[k].append(diff[k]["mean"])
                paired[k].extend(diff[k]["paired"])
            cells={}
            for f in (200,300,500):
                for g in (500,750,1000):
                    name=f"slo_{f}_{g}"
                    cells[name]=[b[name],a[name]]
                    grid[name].append(a[name]-b[name])
            d=json.loads(path.read_text())
            cases[path.stem]=dict(seed=c["seed"],orders=orders(d,target),control_then_path=cells)
        report[opening]=dict(cases=cases,
            reduction_pct={k:dict(by_cohort=v,avg=round(mean(v),4),
                                  pairs_improved=sum(x>0 for x in paired[k]),
                                  pairs=len(paired[k])) for k,v in gains.items()},
            extra_requests=grid)
    return dict(total=data["total"],unique_histories=data["unique_histories"],results=report)


if __name__=="__main__":
    print(json.dumps(assess([Path(x) for x in sys.argv[1:]]),indent=2))
