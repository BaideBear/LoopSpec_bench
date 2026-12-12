"""On a frozen admission calendar, what can reordering alone recover?"""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

from relay import PRIMARY
from relay_decisions import build


def match(slots,windows):
    # Each item consumes one discrete start. The first eligible start can
    # always go to the available item with the earliest right endpoint:
    # if another item had that start, exchange them without a new conflict.
    left=set(windows)
    assignments={}
    for idx,t in enumerate(slots):
        eligible=[j for j in left if windows[j][0]<=t<=windows[j][1]]
        if eligible:
            j=min(eligible,key=lambda j:(windows[j][1],j))
            assignments[j]=idx
            left.remove(j)
    return assignments


def check():
    # Exhaustive maximum matching on small instances, including tied slots.
    for slots in ([1,2,3],[1,1,3]):
        for trial in product([(0,0),(0,1),(1,2),(1,3),(2,2),(2,3),(3,3)],repeat=3):
            expected=0
            for choice in product(range(-1,3),repeat=3):
                jobs=[v for v in choice if v>=0]
                if len(set(jobs))!=len(jobs):
                    continue
                if all(v<0 or trial[v][0]<=t<=trial[v][1] for v,t in zip(choice,slots)):
                    expected=max(expected,len(jobs))
            assert len(match(slots,dict(enumerate(trial))))==expected


def count(r,items):
    vacancies=[(now,j) for now,changes,*_ in r["events"] for i,j,op in changes if i<8]
    assert len(vacancies)==16 and len(set(j for _,j in vacancies))==16
    onset={j:t for t,j in vacancies}
    early={v["j"] for v in items}
    assert all(v["admission"]==onset[v["j"]] for v in items)
    windows={v["j"]:(v["first"],v["first"]+750-(v["second"]-v["admission"])) for v in items}
    actual=sum(not v["late"] for v in items)
    same=match([t for t,j in vacancies if j in early],windows)
    all_slots=match([t for t,j in vacancies],windows)
    # Ignore all post-admission work for a deliberately optimistic upper bound.
    zero=match([t for t,j in vacancies],{v["j"]:(v["first"],v["first"]+750) for v in items})
    assert actual<=len(same)<=len(all_slots)<=len(zero)<=len(early)
    counts=dict(advanced=len(early),met=actual,within_early=len(same),
                all_starts=len(all_slots),instant=len(zero))
    return dict(rep=r["rep"],counts=counts,vacancies=vacancies,windows=windows,
                assigned_in_all=all_slots)


def report(root,last):
    check()
    d=build(root,last)
    assert d==json.loads((root/"relay_decisions.json").read_text())
    out={}
    for key,value in d.items():
        result={}
        for mode in (PRIMARY,"protect","rotate"):
            total=Counter()
            cases={}
            for batch,rows in value["cases"].items():
                trials=json.loads((root/(batch+".json")).read_text())
                cases[batch]=[]
                for v in rows:
                    if v["arm"]!=mode:
                        continue
                    r=next(r for r in trials["runs"] if r["arm"]==mode and r["rep"]==v["rep"])
                    part=count(r,v["returns"])
                    total.update(part["counts"])
                    cases[batch].append(part)
            result[mode]=dict(totals=total,cases=cases)
        out[key]=result
    return out


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
