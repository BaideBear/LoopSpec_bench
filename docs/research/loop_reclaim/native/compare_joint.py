"""Aggregate independent documents with one mean per matched sweep, CPU only."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys
import json
from audit_joint import audit


def compare(paths):
    docs, samples, groups = set(), set(), defaultdict(list)
    rows = []
    runs = positions = 0
    for path in paths:
        raw = json.loads(path.read_text())
        a = audit(path)
        assert raw["document"] not in docs and not set(raw["samples"]) & samples
        docs.add(raw["document"])
        samples.update(raw["samples"])
        runs += a["runs"]
        positions += a["matched"]
        for arm in a["rows"]:
            assert arm["spacing"] == 9.0
            groups[arm["name"]].append(arm)
        work = ("ticks", "hits", "corrected", "ignored", "waste", "groups", "head_roles", "admitted")
        per_rep = []
        for rep in range(raw["repeats"]):
            selected = {r["name"]:r for r in raw["runs"] if r["rep"] == rep}
            same = {s: all(selected["both"][f] == selected[s][f] for f in work)
                    for s in ["both-split","both-small"]}
            per_rep.append(same)
        diff = {sid: next(i for i,(x,y) in enumerate(zip(large,small,strict=True)) if x!=y)
                for sid,large,small in zip(raw["samples"],raw["ar_solo"]["tokens"],
                                           raw["ar_small"]["tokens"],strict=True)
                if large != small}
        rows.append(dict(file=path.name, same_ar=a["same_ar"], first_different_offset=diff,
                         same_work=per_rep))
    keys = ("ms","mean_completion","first_p95","gap_p95","ticks","heads","corrected",
            "misses","waste","packs")
    summary = {}
    for arm, records in groups.items():
        assert len(records) == len(paths)
        summary[arm] = {k:round(mean(r[k] for r in records),3) for k in keys}
    deltas = {}
    for name in groups:
        if name == "both" or (name == "both-small" and not all(r["same_ar"] for r in rows)):
            continue
        deltas[name] = {k: round(100*(1-summary["both"][k]/summary[name][k]),2)
                        for k in keys[:4]}
    return dict(requests=len(samples), documents=len(docs), runs=runs, matched=positions,
                checks=rows, means=summary, both_reduction_percent=deltas)


if __name__ == "__main__":
    print(json.dumps(compare([Path(p) for p in sys.argv[1:]]),indent=2))
