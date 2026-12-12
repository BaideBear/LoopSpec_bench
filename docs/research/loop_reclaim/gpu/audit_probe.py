"""CPU diagnostics for same-prefix branch counterfactuals. Token counts only."""

import json
from pathlib import Path
from statistics import mean
import sys


def audit(data):
    records = data["records"]
    cfg = data["config"]
    assert len(records) == cfg["steps"] and all(len(g) == cfg["batch"] for g in records)
    assert data["deterministic"] and not data["target_disagreements"]
    total = checks = 0
    for lane in zip(*records):
        remaining = sum(r[4] for r in lane)
        total += remaining
        for m, j, p, g, y, z, s in lane:
            assert 0 <= m <= 15 and 0 <= j <= 15 and 0 <= p <= 1 and g >= 0
            assert 1 <= y <= 16 and y <= z <= 32 and 1 <= s <= 32
            assert z == y or (m + 1 == y and z - y <= 16)
            assert s == (z if z > y else min(m + 1, y))
            checks += min(z, remaining)
            remaining -= y
    assert total == data["verified"] and checks == data["matched_positions"]


def describe(rows):
    if not rows:
        return {}

    def avg(fn):
        return round(mean(fn(r) for r in rows), 3)

    return dict(
        n=len(rows),
        one=avg(lambda r: r[4]),
        reach=avg(lambda r: r[5] > r[4]),
        extra=avg(lambda r: r[5] - r[4]),
        lost=avg(lambda r: r[5] - r[6]),
        net=avg(lambda r: r[6] - r[4]),
        p8=avg(lambda r: r[2]),
    )


def report(data):
    audit(data)
    records = data["records"]
    rows = sum(records, [])
    print("all", describe(rows))
    for lo, hi in ((0, 3), (4, 7), (8, 11), (12, 14), (15, 15)):
        band = [x for x in rows if lo <= x[0] <= hi]
        print((lo, hi), describe(band))
        print("   p8>=.9", describe([x for x in band if x[2] >= 0.9]))
    rules = {
        "longest": lambda r: r[0],
        "shortest": lambda r: -r[0],
        "confident": lambda r: r[2],
        "perfect": lambda r: r[6] - r[4],
    }
    for k in (4, 6, 8):
        for name, score in rules.items():
            gain = spread = base = 0
            for group in records:
                one = sum(r[4] for r in group)
                base += one
                selected = sorted(group, key=score, reverse=True)[:k]
                extra = sum(r[6] - r[4] for r in selected)
                gain += extra
                spread += min(256 - one, extra)
            print(
                "K",
                k,
                name,
                "unbounded",
                gain,
                "at most with 256 rows",
                spread,
                "relative to one",
                round(spread / base, 4),
            )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        report(json.loads(Path(path).read_text()))
