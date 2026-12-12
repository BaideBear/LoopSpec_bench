"""Validate the traffic archives across development milestones (run on n33 CPU)."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

from audit_traffic import audit
from continuation_report import report
from loan_report import describe
from summarize_traffic import evaluate


def check(root,last):
    assert last>=12
    paths=[root/f"traffic{i:02}.json" for i in range(1,last+1)]
    base=paths[:11]
    more=paths[11:]
    assert evaluate(base)==json.loads((root/"traffic_summary.json").read_text())
    assert {p.stem:describe(p) for p in base[3:]}==json.loads((root/"loan_report.json").read_text())
    recent=report(paths[9:])
    assert recent==json.loads((root/"continuation_report.json").read_text())
    archives={}
    inputs=set()
    recent_ids=set()
    totals=Counter()
    extra=Counter()
    target=None
    for p in paths:
        d=json.loads(p.read_text())
        checked=audit(p)
        assert checked==json.loads(p.with_name(p.stem+"_audit.json").read_text())
        model=(d["model"],d["cohort"])
        if target is None:
            target=model
        assert target==model
        inputs.update(d["inputs"])
        if p in more:
            recent_ids.update(d["inputs"])
        counts={k:checked[k] for k in ("runs","outputs","swaps")}
        totals.update(counts)
        if p in more:
            extra.update(counts)
        archives[p.stem]=dict(sha256=sha256(p.read_bytes()).hexdigest(),**counts,
            seed=d["cfg"]["seed"],pattern=d["cfg"]["pattern"],cap=d["cfg"]["cap"],
            stagger=d["cfg"].get("stagger",False),committed=d["cfg"].get("committed",0),
            distinct_inputs=len(set(d["inputs"])),backed=d["cfg"]["backed"],
            device=d["device"],source_set=sha256(json.dumps(d["sources"],sort_keys=True).encode()).hexdigest())
    return dict(model=target[0],cohort=target[1],totals=dict(totals,distinct_inputs=len(inputs)),
                since_12=dict(extra,distinct_inputs=len(recent_ids)),archives=archives)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
