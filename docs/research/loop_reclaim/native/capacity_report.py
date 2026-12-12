"""Check whether results on the 12-slot graph carry over to an actual 8-slot KV pool."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from fairness_report import trials,combine,rounded,changes,build


def cross(original,d):
    # Graph shape may affect bf16 rounding. Assess equivalence over all
    # common positions; references may include different extra suffixes.
    for key in ("inputs","ids","model","cohort","origins","work","arrivals","cfg",
                "stops","committed_only","arms","repeats"):
        assert original[key]==d[key],key
    starts=[]
    positions=diffs=0
    for i,(a,b) in enumerate(zip(original["reference"],d["reference"],strict=True)):
        limit=len(original["base"][i])+original["work"][i]
        limit=max(limit,len(d["base"][i])+d["work"][i])
        assert min(len(a),len(b))>=limit
        positions+=limit
        diffs+=sum(x!=y for x,y in zip(a[:limit],b[:limit],strict=True))
        if any(original[key][i]!=d[key][i] for key in ("pre_drop","initial","base")):
            starts.append(i)
    assert d["allocation"]["slots"]==d["cfg"]["cap"]==8
    return dict(changed_starts=starts,reference_positions=positions,reference_diffs=diffs,
                original_peak=original["peak"],peak=d["peak"],allocation=d["allocation"])


def evaluate(root,last):
    assert last in (21,22)
    selected=build(root,20)
    assert selected==json.loads((root/"fairness_report.json").read_text())
    results={}
    sources=None
    for i in range(21,last+1):
        path=root/f"traffic{i}.json"
        original=json.loads((root/f"traffic{i-2}.json").read_text())
        d,a,values=trials(path)
        if sources is None:
            sources=d["sources"]
        assert sources==d["sources"]
        crosscheck=cross(original,d)
        arms={k:combine(v) for k,v in values.items()}
        results[path.stem]=dict(sha256=sha256(path.read_bytes()).hexdigest(),
            cross=crosscheck,arms={k:rounded(v) for k,v in arms.items()},
            change=changes(arms,selected["selected"],selected["baseline"]),
            runs=a["runs"],outputs=a["outputs"],swaps=a["swaps"])
    return dict(selected=selected["selected"],baseline=selected["baseline"],cases=results)


if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
