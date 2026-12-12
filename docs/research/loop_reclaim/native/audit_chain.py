"""Independent structural checks on all arms and times in a chain sweep."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import json
import sys


def audit(path):
    data = json.loads(path.read_text())
    assert data["status"] == "ok"
    ref = data["ar_solo"]
    assert ref["width"] == 1 and ref["solo"] and not ref["proposed"]
    n, k = len(data["samples"]), data["positions"]
    assert all(len(t) == k for t in ref["tokens"]) and len(ref["tokens"]) == n
    profiles = {s["name"]: s for s in data["arms"]}
    expected = set(product(range(data["repeats"]), data["intervals"], profiles))
    groups = defaultdict(list)
    for row in data["runs"]:
        name, spacing = row["name"], row["spacing"]
        expected.remove((row["rep"],spacing,name))
        assert row["tokens"] == ref["tokens"]
        assert row["hits"] + row["rejected"] == row["proposed"]
        assert row["rows"]["pre"] == n*k + row["rejected"] == sum(row["starts"])
        assert row["rows"]["core"] == n*k*8 + row["wasted"]
        assert row["rows"]["head"] == n*k + row["proposed"]
        assert row["calls"]["core"] == sum(g>0 for g in row["groups"])
        assert row["ticks"] == len(row["groups"])
        assert all(0 <= g <= 8 for g in row["groups"])
        if profiles[name].get("relock"):
            assert max(row["groups"]) <= 3
        else:
            assert 0 not in row["groups"]
        if not row["solo"]:
            assert sum(row["groups"]) == row["packs"]["core"]
        phases = set(profiles[name]["phases"])
        if phases:
            assert all(i in phases or not num for i,num in enumerate(row["starts"]))
            assert all(t % 8 in phases for t in row["failed_at"])
            assert max(row["groups"]) <= len(phases)
        elif profiles[name]["admission"] == "wait":
            assert all(t % row["gap"] == 0 for t in row["admitted"])
        assert len(row["emitted_ms"]) == n
        first, complete = [], []
        for i, times in enumerate(row["emitted_ms"]):
            assert len(times) == k and times == sorted(times)
            assert i*spacing <= row["admitted_ms"][i] <= times[0] <= times[-1] <= row["ms"]
            first.append(times[0] - i*spacing)
            complete.append(times[-1] - i*spacing)
        assert abs(mean(complete) - row["completion"]["mean"]) <= .0002
        assert abs(mean(first) - row["first"]["mean"]) <= .0002
        assert abs(max(first) - row["first"]["p95"]) <= .0002  # n<=16
        groups[(spacing,name)].append(row)
    assert not expected
    out = []
    for (spacing,name), rows in sorted(groups.items()):
        def avg(fn):
            return round(mean(fn(r) for r in rows), 3)
        out.append(dict(spacing=spacing, name=name, ms=avg(lambda r:r["ms"]),
                        mean_completion=avg(lambda r:r["completion"]["mean"]),
                        first_p95=avg(lambda r:r["first"]["p95"]),
                        gap_p95=avg(lambda r:r["gaps"]["p95"]),
                        ticks=avg(lambda r:r["ticks"]), packs=avg(lambda r:r["packs"]["core"]),
                        max_depth_groups=max(max(r["groups"]) for r in rows),
                        head_calls=avg(lambda r:r["calls"]["head"]),
                        rejected=avg(lambda r:r["rejected"]), waste=avg(lambda r:r["wasted"])))
    return dict(runs=len(data["runs"]), matched=n*k*len(data["runs"]), rows=out)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
