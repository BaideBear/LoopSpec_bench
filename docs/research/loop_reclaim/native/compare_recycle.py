"""Cluster CPU. Match requests by id and separate queueing from active time."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

from audit_cadence import audit


def compare(file):
    data=json.loads(file.read_text())
    check=audit(file)
    assert data["ids"] and len(data["ids"])%3==0
    grouped=defaultdict(list)
    for r in data["runs"]:
        group=grouped[r["pattern"],r["policy"]]
        active=[ts[-1]-ts[0] for ts in r["times"]]
        group.append(active)
    out={}
    for p,arms in check["means"].items():
        active={k:[mean(x) for x in zip(*grouped[p,k],strict=True)] for k in arms}
        times={k:dict(overall=round(mean(v),3),
                    by_task=[round(mean(v[i::3]),3) for i in range(3)]) for k,v in active.items()}
        pairs={}
        for a,b in combinations(arms,2):
            v=active[a]
            w=active[b]
            pairs[b+" vs "+a]=dict(
                drain=round(100*(1-arms[b]["ms"]/arms[a]["ms"]),3),
                finish=round(100*(1-arms[b]["finish"]/arms[a]["finish"]),3),
                active=round(100*(1-mean(w)/mean(v)),3),
                faster=sum(y<x for x,y in zip(v,w)),
                by_task=[round(100*(1-mean(w[i::3])/mean(v[i::3])),3) for i in range(3)])
        out[p]=dict(active=times,pairs=pairs)
    return out


if __name__=="__main__":
    files=list(map(Path,sys.argv[1:]))
    assert files and len(set(files))==len(files)
    ids=[i for f in files for i in json.loads(f.read_text())["inputs"]]
    assert len(ids)==len(set(ids))
    print(json.dumps({f.name:compare(f) for f in files},indent=2))
