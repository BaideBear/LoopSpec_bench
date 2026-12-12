"""Check transfer and commit boundaries, then compute paired resume latencies on cluster."""

import json
from pathlib import Path
from statistics import mean, median
import sys


def milestone(r, k):
    assert k >= 1
    for c, t in zip(r["counts"], r["ms"], strict=True):
        k -= c
        if k <= 0:
            return t
    raise AssertionError("milestone not delivered")


def layout(data):
    assert data["deterministic"] and data["bytes_per_token"] == 2830080
    g = data["groups"]
    assert len(g) == 32 and g[0] == [0, 1, 126, 127, 128, 129, 130, 131]
    assert sorted(sum(g, [])) == list(range(134))
    for j in range(1, 32):
        assert g[j] == list(range(4 * j - 2, 4 * j + 2)) + ([132, 133] if j == 8 else [])
    assert data["phases"] == [
        "draft_ready",
        "r8_ready",
        "all_ready",
        "front",
        "expanded",
        "verified",
    ]


def audit(data):
    cfg = data["config"]
    layout(data)
    methods = cfg["methods"].split(",")
    cases = data["cases"]
    datasets = cfg["datasets"].split(",")
    assert len(cases) == len(cfg["lengths"]) * cfg["samples"]
    for i, case in enumerate(cases):
        assert case["context"] == cfg["lengths"][i // cfg["samples"]]
        assert case["index"] == cfg["offset"] + i % cfg["samples"]
        assert case["dataset"] == datasets[(i % cfg["samples"]) % len(datasets)]
        assert set(case["results"]) == set(methods)
        assert len(case["order"]) == cfg["pairs"]
        for j, order in enumerate(case["order"]):
            assert sorted(order) == sorted(methods)
            if j % 2:
                assert order == case["order"][j - 1][::-1]
        hashes = set()
        first = {}
        for name, rows in case["results"].items():
            assert len(rows) == cfg["pairs"]
            policy, depth = name[:-1], int(name[-1])
            for r in rows:
                hashes.add(r["sha"])
                m = r["depth"]
                assert 1 <= m <= depth <= 4 and (policy == "native" or m == depth)
                counts, ts = r["counts"], r["ms"]
                assert len(counts) == len(ts) > 0
                assert 1 <= counts[0] <= 16 * m and all(1 <= c <= 16 for c in counts[1:])
                assert sum(counts[:-1]) < cfg["tokens"] <= sum(counts)
                assert all(a < b for a, b in zip([0] + ts[:-1], ts))
                assert first.setdefault(m, counts[0]) == counts[0]
                draft, early, full, a, b, c = r["phases"]
                assert 0 < draft < early < full <= c + 0.05
                assert early <= a + 0.05 and a <= b <= c and c <= ts[0] + 0.5
                if policy == "bulk":
                    assert full <= a
        assert len(hashes) == 1 and case["disagreements"] == {next(iter(hashes)): []}
        sizes = [first[m] for m in sorted(first)]
        assert sizes == sorted(sizes)


def report(data):
    audit(data)
    cfg = data["config"]
    for n in cfg["lengths"]:
        cases = [c for c in data["cases"] if c["context"] == n]
        print(n, "bytes", data["bytes_per_token"] * n)
        for name in cfg["methods"].split(","):

            def avg(fn):
                return round(mean(median(fn(r) for r in c["results"][name]) for c in cases), 2)

            print(
                name,
                "first",
                [c["results"][name][0]["counts"][0] for c in cases],
                "T1/8/16/32",
                [avg(lambda r: milestone(r, k)) for k in (1, 8, 16, 32, 64) if k <= cfg["tokens"]],
                "phases",
                [avg(lambda r: r["phases"][j]) for j in range(6)],
            )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        report(json.loads(Path(path).read_text()))
