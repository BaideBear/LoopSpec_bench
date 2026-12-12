"""Run on cluster CPU to cross-check evidence from actual joint-head GPU runs."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json
import sys


def audit(path):
    raw = json.loads(path.read_text())
    assert raw["status"] == "ok"
    reference = raw["ar_solo"]
    assert reference["width"] == 1 and reference["solo"] and not reference["proposed"]
    n, k = len(raw["samples"]), raw["positions"]
    assert n == len(reference["tokens"]) and all(len(t)==k for t in reference["tokens"])
    count = n*k
    expected = {(a["name"],d,r) for a in raw["arms"] for d in raw["intervals"]
                for r in range(raw["repeats"])}
    small = raw.get("ar_small")
    if small is not None:
        assert small["width"] == 1 and small["solo"] and not small["proposed"]
    groups = defaultdict(list)
    for row in raw["runs"]:
        name, delay = row["name"], row["spacing"]
        expected.remove((name,delay,row["rep"]))
        arm = next(a for a in raw["arms"] if a["name"] == name)
        baseline = small if arm.get("narrow") else reference
        assert row["tokens"] == baseline["tokens"]
        assert row["proposed"] == row["rejected"] + row["hits"]
        assert row["rows"]["pre"] == count + row["rejected"]
        assert row["rows"]["core"] == 8*count+row["waste"]
        assert row["rows"]["head"] == sum(row["head_roles"].values())
        assert row["head_roles"]["commit"] == count
        assert row["ticks"] == len(row["groups"]) == row["calls"]["core"]
        assert row["packs"]["core"] == sum(row["groups"])
        if arm["wait"]:
            assert all(t % arm["gap"] == 0 for t in row["admitted"])
            assert max(row["groups"]) <= 8 // arm["gap"]
            if arm["joint"]:
                assert row["calls"]["head"] <= row["ticks"] // arm["gap"]
        assert len(row["emitted_ms"]) == n
        for i,times in enumerate(row["emitted_ms"]):
            assert len(times)==k and times == sorted(times)
            assert i*delay <= times[0] <= times[-1] <= row["ms"]
        assert abs(row["completion"]["mean"] -
                   mean(t[-1]-i*delay for i,t in enumerate(row["emitted_ms"]))) < .0002
        groups[(delay,name)].append(row)
    assert not expected
    result = []
    for (spacing,name), rows in sorted(groups.items()):
        def avg(fn):
            return round(mean(fn(r) for r in rows),3)
        result.append(dict(spacing=spacing, name=name, ms=avg(lambda r:r["ms"]),
                           mean_completion=avg(lambda r:r["completion"]["mean"]),
                           first_p95=avg(lambda r:r["first"]["p95"]),
                           gap_p95=avg(lambda r:r["gaps"]["p95"]),
                           ticks=avg(lambda r:r["ticks"]), packs=avg(lambda r:r["packs"]["core"]),
                           heads=avg(lambda r:r["calls"]["head"]),
                           review_rows=avg(lambda r:r["head_roles"]["review"]),
                           corrected=avg(lambda r:r["corrected"]),
                           misses=avg(lambda r:r["root_misses"]),
                           waste=avg(lambda r:r["waste"])))
    return dict(same_ar=None if small is None else small["tokens"] == reference["tokens"],
                runs=len(raw["runs"]), matched=count*len(raw["runs"]), rows=result)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
