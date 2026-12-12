"""Recompute TTk from per-lane emissions across compacting native tail rounds."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys


def packets(item, n, target, pairs, mode):
    counts = item["counts"]
    assert len(item["ms"]) == pairs
    assert all(
        len(t) == len(counts) and all(x > y for x, y in zip(t, [0] + t[:-1])) for t in item["ms"]
    )
    assert all(len(row) == n for row in counts)
    lanes = [[] for _ in range(n)]
    for j, row in enumerate(counts):
        for lane, c in zip(lanes, row):
            if len(lane) == target:
                assert c == 0
            else:
                assert 1 <= c <= 16 + int(j == 0 and mode in ("seed", "copy"))
                if j:
                    assert c + len(lane) <= target
                lane.extend([j] * min(c, target - len(lane)))
    assert all(len(lane) == target for lane in lanes)
    assert max(lane[-1] for lane in lanes) + 1 == len(counts)
    ts = [median(col) for col in zip(*item["ms"])]
    result = dict(
        first=mean(min(k, target) for k in counts[0]),
        block=mean(counts[0]),
        wall=median(t[-1] for t in item["ms"]),
        calls=len(counts),
    )
    for k in sorted({1, 2, 4, 8, 16, target}):
        if k <= target:
            result["t" + str(k)] = mean(ts[lane[k - 1]] for lane in lanes)
    return result


def audit(data):
    cfg = data["config"]
    assert data["deterministic"]
    rows = defaultdict(list)
    expected = {
        (d, cfg["offset"] + j * cfg["batch"])
        for d in cfg["datasets"].split(",")
        for j in range(cfg["groups"])
    }
    for g in data["panels"]:
        expected.remove((g["dataset"], g["offset"]))
        assert len(g["lengths"]) == cfg["batch"]
        methods = g["results"]
        assert methods["normal"]["counts"][0] == [1] * cfg["batch"]
        assert {x["sha"] for x in methods.values()} == {methods["normal"]["sha"]}
        assert g["target_disagreements"] == {methods["normal"]["sha"]: []}
        for mode, v in methods.items():
            summary = packets(v, cfg["batch"], cfg["tokens"], cfg["pairs"], mode)
            rows[g["dataset"], mode].append(summary)
            rows["overall", mode].append(summary)
    assert not expected
    return {
        key: {m: round(mean(r[m] for r in values), 2) for m in values[0]}
        for key, values in rows.items()
    }


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        for k, v in sorted(audit(json.loads(Path(path).read_text())).items()):
            print(k, v)
