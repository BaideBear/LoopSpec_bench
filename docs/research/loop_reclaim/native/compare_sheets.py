"""Paired workload summaries. Never select the best clock rotation per sheet."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json
import sys
from audit_chain import audit


def compare(files):
    groups = defaultdict(list)
    seen, documents = set(), set()
    visits = 0
    for path in files:
        src = json.loads(path.read_text())
        assert not seen.intersection(src["samples"]) and src["document"] not in documents
        seen.update(src["samples"])
        documents.add(src["document"])
        a = audit(path)
        visits += a["matched"]
        for row in a["rows"]:
            assert row["spacing"] == 9.0
            groups[row["name"]].append(row)
    keys = ("ms","mean_completion","first_p95","gap_p95","packs","head_calls","waste")
    result = {}
    for mode, rows in groups.items():
        assert len(rows) == len(files)
        result[mode] = {k:round(mean(r[k] for r in rows),3) for k in keys}
    base = ["wait8","wait12","relock12","wait16"]
    comparisons = {}
    for k in keys[:4]:
        best = min(base,key=lambda b:result[b][k])
        comparisons[k] = dict(best_single_baseline=best,
                              baseline_value=result[best][k],
                              **{name:round(100*(1-result[name][k]/result[best][k]),2)
                                 for name in ("cycle","cycle-alt")})
    return dict(unique_requests=len(seen), documents=len(documents), matched=visits,
                arm_means=result, reduction_percent_vs_best_fixed=comparisons)


if __name__ == "__main__":
    print(json.dumps(compare([Path(p) for p in sys.argv[1:]]),indent=2))
