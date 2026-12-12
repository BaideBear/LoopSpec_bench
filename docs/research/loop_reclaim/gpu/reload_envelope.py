"""Offline lower envelope of randomized single/dual assignments on measured cases.

Grants the comparison policy knowledge of the measured mean for each case.
Assumes linear expectations under randomization, ignores selection costs and
makes no claim about deadlines on each realization.
"""

from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median
import sys
from audit_reload import audit, metric


def point(c, key):
    rows = c["results"][key]
    return tuple(median(metric(r, k) for r in rows) for k in (1, 32))


def lower(points, budget):
    feasible = [y for x, y in points if x <= budget]
    for (x, y), (a, b) in combinations(sorted(points), 2):
        if x < budget < a:
            feasible.append(y + (b - y) * (budget - x) / (a - x))
    return min(feasible)


def policies(cases, keys, budget, mode):
    # Under a global cap, the feasible region is the average of per-case
    # convex hulls. Start at minimum latency per case and take marginal
    # improvements in descending order on each lower hull.
    groups = [cases] if mode == "static" else [[c] for c in cases]
    hulls = []
    for group in groups:
        pts = sorted([tuple(map(mean, zip(*(point(c, k) for c in group)))) for k in keys])
        hull = []
        for x, y in pts:
            if hull and hull[-1][1] <= y:
                continue
            while len(hull) >= 2:
                a, b = hull[-2]
                u, v = hull[-1]
                if (v - b) * (x - u) < (y - v) * (u - a):
                    break
                hull.pop()
            hull.append((x, y))
        hulls.append(hull)
    if mode == "each":
        return mean(lower(h, h[0][0] + budget) for h in hulls)
    cost = budget * len(hulls)
    y = sum(h[0][1] for h in hulls)
    slopes = sorted(((v - b) / (u - a), u - a) for h in hulls for (a, b), (u, v) in zip(h, h[1:]))
    for slope, dx in slopes:
        buy = min(dx, cost)
        y += slope * buy
        cost -= buy
    return y / len(hulls)


def report(data):
    audit(data)
    cases = data["cases"]
    assert all(
        point(c, "stream1")[0] <= point(c, k)[0]
        for c in cases
        for k in ("native2", "stream2", "thin-4-128")
    )
    base, observed = [
        tuple(map(mean, zip(*(point(c, k) for c in cases)))) for k in ("stream1", "bytes2")
    ]
    print("baseline, observed", base, observed)
    for budget in [observed[0] - base[0], 5.0]:
        for mode in ["static", "global", "each"]:
            keys = ["stream1", "native2", "stream2"]
            without = policies(cases, keys, budget, mode)
            with_thin = policies(cases, keys + ["thin-4-128"], budget, mode)
            print(
                f"{budget:.3f}", mode, "binary", round(without, 3), "plus thin", round(with_thin, 3)
            )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(json.loads(Path(path).read_text()))
