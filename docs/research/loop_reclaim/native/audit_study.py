"""Verify the full finite traffic study and report paired effects within graph shape."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

from audit_traffic import audit
from capacity_report import evaluate
from check_arrivals import check
from heldout_audit import run
from fairness_report import combine, trials


def check_all(root):
    def read(name):
        return json.loads((root/(name+".json")).read_text())

    assert check(root,16)==read("arrivals_manifest")
    cap=evaluate(root,22)
    assert cap==read("capacity_report")
    assert run(root,22)==read("heldout_summary")
    assert cap["baseline"]=="slack@2/path"
    assert cap["selected"]["sany+cap"]=="sany+cap@3/path"
    hashes={}
    counts=Counter()
    sets={}
    for i in range(1,23):
        key=f"traffic{i:02}"
        path=root/(key+".json")
        d=read(key)
        assert (d["model"],d["cohort"])==tuple(read("arrivals_manifest")[k] for k in ("model","cohort"))
        a=audit(path)
        assert a==read(key+"_audit")
        hashes[key]=sha256(path.read_bytes()).hexdigest()
        counts.update({k:a[k] for k in ("runs","outputs","swaps")})
        assert all(r[-1]==q for r,q in zip(d["origins"],d["ids"],strict=True))
        sets[i]=dict(history=set(d["inputs"]),query=set(d["ids"]))
    overlap={}
    for label in ("history","query"):
        def union(ids):
            return set().union(*(sets[i][label] for i in ids))
        hold=union([19,20])
        tune=union([17,18])
        prior=union(range(1,19))
        overlap[label]=dict(all=len(union(range(1,23))),prior=len(prior),tuning=len(tune),
            heldout=len(hold),shared_between_holdouts=len(sets[19][label]&sets[20][label]),
            also_in_tuning=len(hold&tune),also_in_prior=len(hold&prior))
        for i in (19,20):
            assert sets[i][label]==sets[i+2][label]
    assert overlap["history"]["also_in_prior"]==0

    pooled={}
    for shape,ids in (("12_slots",[19,20]),("8_slots",[21,22])):
        values=[trials(root/f"traffic{i}.json")[2] for i in ids]
        arms={}
        for name in values[0]:
            rows=values[0][name]+values[1][name]
            v=combine(rows)
            arms[name]=dict(passed=sum(v["counts"]),requests=24*len(rows),
                **{k:round(v[k],5) for k in ("rate","mean_finish","old_finish","old_mean_token",
                   "new_finish","new_second","worst_gap","wire_GB","ms")})
        focus=arms[cap["selected"]["sany+cap"]]
        changes={}
        for name in ("slack@2/path","slack@3/path","urgent@3/path","urgent@4/path"):
            changes[name]={k:round(100*(focus[k]/arms[name][k]-1),4) for k in focus
                           if k not in ("requests","passed")}
        pooled[shape]=dict(indices=ids,arms=arms,change_percent_vs_whole=changes,
            peak_GB=[round(read(f"traffic{i}")["peak"]/1e9,4) for i in ids])
    return dict(totals=counts,overlap=overlap,pooled=pooled,raw_sha256=hashes)


if __name__=="__main__":
    print(json.dumps(check_all(Path(sys.argv[1])),indent=2))
