"""Validate all reloaded lanes, event dependencies, and the on-line admission decision."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys
from audit_resume import layout, milestone


def policy_check(name, r, cfg):
    n = cfg["batch"]
    policy, limit = name[:-1], int(name[-1])
    m = r["depth"]
    assert 1 <= m <= limit <= 4
    draft, early, full, a, b, c = r["phases"]
    assert 0 < draft < early < full <= c + 0.05
    assert early <= a + 0.05 and a <= b <= c and c <= r["ms"][0] + 0.5
    if policy == "bulk":
        assert full <= a
    if policy == "native":
        g = r["gates"]
        assert len(g) == min(limit - 1, m) and all(0 <= x <= n for x in g)
        assert all(2 * x >= n for x in g[: m - 1])
        if m < limit:
            assert 2 * g[-1] < n
    elif policy == "slack":
        spare = early * (134 / 42) - a
        assert abs(r["spare"] - spare) < 1e-4
        assert m == next((j for j in range(1, limit) if spare < cfg["costs"][j - 1]), limit)
    else:
        assert policy in ("stream", "coarse", "bulk") and m == limit


def audit(data):
    cfg = data["config"]
    layout(data)
    datasets = cfg["datasets"].split(",")
    methods = cfg["methods"].split(",")
    n = cfg["batch"]
    assert len(data["cases"]) == cfg["groups"] * len(datasets)
    for i, case in enumerate(data["cases"]):
        ds, j = divmod(i, cfg["groups"])
        assert case["dataset"] == datasets[ds] and case["index"] == cfg["offset"] + j * n
        assert len(case["lengths"]) == n and all(0 < x <= 3968 for x in case["lengths"])
        assert set(case["results"]) == set(methods) and len(case["order"]) == cfg["pairs"]
        for k, order in enumerate(case["order"]):
            assert sorted(order) == sorted(methods)
            if k % 2:
                assert order == case["order"][k - 1][::-1]
        hashes = set()
        first = {}
        for name, rows in case["results"].items():
            assert len(rows) == cfg["pairs"]
            for r in rows:
                policy_check(name, r, cfg)
                hashes.add(r["sha"])
                m = r["depth"]
                counts, ts = r["counts"], r["ms"]
                assert len(counts) == len(ts) > 0 and all(len(row) == n for row in counts)
                assert all(a < b for a, b in zip([0] + ts[:-1], ts))
                assert first.setdefault(m, counts[0]) == counts[0]
                remaining = [cfg["tokens"]] * n
                for tick, row in enumerate(counts):
                    assert max(remaining) > 0
                    for lane, c in enumerate(row):
                        if not tick:
                            assert 1 <= c <= 16 * m
                        elif remaining[lane]:
                            assert 1 <= c <= min(remaining[lane], 16)
                        else:
                            assert c == 0
                        remaining[lane] = max(0, remaining[lane] - c)
                assert not any(remaining)
        assert len(hashes) == 1 and case["disagreements"] == {next(iter(hashes)): []}
        for lane in zip(*(first[d] for d in sorted(first))):
            assert list(lane) == sorted(lane)


def metric(r, k):
    return mean(milestone(dict(counts=counts, ms=r["ms"]), k) for counts in zip(*r["counts"]))


def summarize(data, dataset):
    cfg = data["config"]
    cases = [c for c in data["cases"] if dataset is None or c["dataset"] == dataset]
    out = {}
    for name in cfg["methods"].split(","):

        def avg(fn):
            return round(mean(median(fn(r) for r in c["results"][name]) for c in cases), 2)

        out[name] = dict(
            depth=dict(Counter(r["depth"] for c in cases for r in c["results"][name])),
            tokens=avg(lambda r: mean(min(x, cfg["tokens"]) for x in r["counts"][0])),
            ms=[avg(lambda r: metric(r, k)) for k in (1, 8, 16, 32, 64) if k <= cfg["tokens"]],
            last=avg(lambda r: r["ms"][-1]),
            restore=avg(lambda r: r["phases"][2]),
        )
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        data = json.loads(Path(path).read_text())
        audit(data)
        print(path)
        for d in data["config"]["datasets"].split(",") + [None]:
            print(d, "T1/8/16/32")
            for name, s in summarize(data, d).items():
                print(name, s)
        for c in data["cases"]:
            print(
                c["dataset"],
                c["index"],
                sum(c["lengths"]),
                [(r["depth"], round(r["spare"], 1)) for r in c["results"].get("slack4", [])],
            )
