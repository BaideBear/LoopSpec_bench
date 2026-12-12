"""Request-level paired completion changes and delivery at fixed deadlines."""

from pathlib import Path
from statistics import median
import json
import sys
from audit_chain import audit


def compare(data, ref="one"):
    audit(data)
    n = data["config"]["batch"]

    def finish(v):
        final = [max(j for j, e in enumerate(v["emissions"]) if e["commits"][i]) for i in range(n)]
        return [[times[j] for j in final] for times in v["ms"]]

    base = finish(data["results"][ref])
    out = {}
    for key, v in data["results"].items():
        differences = [[x - y for x, y in zip(a, b)] for a, b in zip(finish(v), base)]
        med = [median(col) for col in zip(*differences)]
        delivered = {}
        for lim in [2000, 3000, 4000]:
            delivered[lim] = median(
                sum(sum(e["commits"]) for e, t in zip(v["emissions"], trace) if t <= lim)
                for trace in v["ms"]
            )
        out[key] = dict(
            earlier=sum(x < 0 for x in med),
            later=sum(x > 0 for x in med),
            min_ms=round(min(med), 2),
            max_ms=round(max(med), 2),
            median_ms=round(median(med), 2),
            tokens=delivered,
        )
    return out


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(file)
        for name, stats in compare(json.loads(Path(file).read_text())).items():
            print(name, stats)
