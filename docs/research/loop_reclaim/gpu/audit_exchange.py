"""Cluster CPU checks for event fences, token delivery and resident service gaps."""

import json
from pathlib import Path
from statistics import mean, median
import sys


def validate_path(path, counts, n=8):
    widths, lanes, cuts, second, scores = path
    assert len(widths) == len(cuts) == len(scores) == n
    assert len(lanes) == len(set(lanes)) == len(second) == 4
    assert all(0 <= i < n for i in lanes)
    assert all(1 <= c <= 16 for c in cuts) and all(0 <= m <= 15 for m in second)
    assert all(0 <= p <= 1 for p in scores)
    assert sorted([scores[i] for i in lanes]) == sorted(scores)[-4:]
    assert sum(widths) == 128
    for i, w in enumerate(widths):
        assert 0 < counts[i] <= w <= (cuts[i] + 16 if i in lanes else 16)


def check_transfer(r, serial):
    p = r["phases"]
    sent, received = p["sent"], p["received"]
    assert len(sent) == len(received) == 32
    for t in (sent, received):
        assert all(x < y for x, y in zip([0] + t[:-1], t))
    assert all(x < y for x, y in zip(sent, received))
    if serial:
        assert sent[-1] < received[0]
    first = r["ms"][r["warm"]]
    assert received[-1] <= first + 0.5
    if r["rule"] != "drain":
        assert received[8] <= p["front"] <= p["joined"] <= first + 0.5
        assert received[-1] <= p["joined"] + 0.05


def check_steps(name, r, target, post_after=13):
    warm = r["warm"]
    m = r["rule"]
    ts = r["ms"]
    steps = r["counts"]
    assert len(ts) == len(steps) > warm >= 0
    assert all(a < b for a, b in zip([0] + ts[:-1], ts))
    if name in ("serial", "drain"):
        assert m == "drain"
    else:
        k, rule = name.split("-")
        if k == "barrier":
            assert warm == 0 and r["phases"]["received"][-1] <= r["phases"]["front"]
        elif k in ("post", "late", "wait"):
            assert warm == 1
            p = r["phases"]
            i = 31 if k == "late" else post_after
            assert 0 < p["hot_compute"] <= p["hot_post"] <= ts[0] + 0.5
            assert p["sent"][i] <= p["hot_post"] <= p["front"]
            if i < 31:
                assert p["hot_post"] <= p["sent"][i + 1]
            if k == "wait":
                assert p["front"] >= p["received"][-1]
        else:
            assert warm == int(k)
        if rule == "gate":
            assert 0 <= r["gate"] <= 8
            rule = "two" if r["gate"] >= 4 else "one"
        assert rule == m and rule in ("one", "two", "thin")
    check_transfer(r, name == "serial")
    if m == "thin":
        validate_path(r["path"], steps[warm])
    cur = [0] * 8
    for t, counts in enumerate(steps):
        assert len(counts) == 8 and sum(counts) > 0
        for lane, c in enumerate(counts):
            if (t < warm and lane < 4) or cur[lane] == target:
                assert c == 0
            else:
                maxc = 32 if t == warm and m in ("two", "thin") else 16
                assert 1 <= c <= min(target - cur[lane], maxc)
                cur[lane] += c
    assert cur == [target] * 8


def audit(data):
    cfg = data["config"]
    assert data["deterministic"] and data["bytes_per_token"] == 2830080
    g = data["groups"]
    assert len(g) == 32 and sorted(sum(g, [])) == list(range(134))
    assert g[0] == [0, 1, 126, 127, 128, 129, 130, 131]
    for i in range(1, 32):
        assert g[i] == list(range(i * 4 - 2, i * 4 + 2)) + ([132, 133] if i == 8 else [])
    assert data["arena"] == data["capacity"] + data["hot_capacity"] + 8 * 128
    assert len(data["cases"]) == cfg["groups"]
    expected = sorted(cfg["methods"].split(","))
    for idx, c in enumerate(data["cases"]):
        assert c["index"] == idx and c["snapshot_equal"]
        assert all(len(c[label]) == 4 and min(c[label]) > 0 for label in ("old", "new", "hot"))
        old, new, hot = map(sum, (c["old"], c["new"], c["hot"]))
        assert max(old, new) <= data["capacity"] and hot <= data["hot_capacity"]
        assert data["arena"] < old + new + hot + 8 * 128
        assert sorted(c["results"]) == expected and len(c["order"]) == cfg["pairs"]
        for j, order in enumerate(c["order"]):
            assert sorted(order) == expected
            if j % 2:
                assert order == c["order"][j - 1][::-1]
        hashes = set()
        schedules = {}
        for name, rows in c["results"].items():
            assert len(rows) == cfg["pairs"]
            for r in rows:
                hashes.add(r["sha"])
                assert r["outgoing_sha"] == c["outgoing_sha"]
                check_steps(name, r, cfg["tokens"], cfg.get("post_after", 13))
                key = (r["warm"], r["rule"])
                assert schedules.setdefault(key, r["counts"]) == r["counts"]
        assert len(hashes) == 1 and c["disagreements"] == {next(iter(hashes)): []}


def describe(r):
    cold, hot = [], []
    gaps = []
    for j, counts in enumerate(zip(*r["counts"])):
        arrivals = []
        prev = peak = 0
        for t, c in zip(r["ms"], counts):
            if c:
                peak = max(peak, t - prev)
                prev = t
                arrivals.extend([t] * c)
        if j >= 4:
            gaps.append(peak)
        (cold if j < 4 else hot).append(arrivals)
    items = dict(
        warm=r["warm"],
        out_ms=r["phases"]["sent"][-1],
        in_ms=r["phases"]["received"][-1],
        hot_gap=mean(gaps),
        peak=max(gaps),
        last=r["ms"][-1],
    )
    if "hot_compute" in r["phases"]:
        items.update(compute=r["phases"]["hot_compute"], post=r["phases"]["hot_post"])
    for k, group in (("cold", cold), ("hot", hot)):
        for t in [1, 16, 32, len(group[0])]:
            items[k + str(t)] = mean(p[t - 1] for p in group)
    return items


def paired(data, name, control):
    """Pair reverse-order repetitions within each input group, in milliseconds."""
    rows = [
        (describe(a), describe(b))
        for case in data["cases"]
        for a, b in zip(case["results"][name], case["results"][control], strict=True)
    ]
    out = {}
    for key in ("cold1", "hot1", "cold32", "hot32", "last", "hot_gap"):
        delta = [a[key] - b[key] for a, b in rows]
        out[key] = (
            round(mean(delta), 2),
            round(min(delta), 2),
            round(max(delta), 2),
            sum(d < 0 for d in delta),
        )
    return out


def report(data):
    audit(data)
    for key in data["config"]["methods"].split(","):
        groups = [[describe(r) for r in c["results"][key]] for c in data["cases"]]
        avg = {k: round(mean(median(x[k] for x in g) for g in groups), 2) for k in groups[0][0]}
        print(key, avg)
    for c in data["cases"]:
        print(c["index"], "positions", [sum(c[k]) for k in ("old", "new", "hot")])
    available = data["cases"][0]["results"]
    for name, baseline in [
        ("0-one", "drain"),
        ("1-one", "0-one"),
        ("1-thin", "1-one"),
        ("1-two", "1-one"),
        ("0-one", "barrier-one"),
        ("post-one", "1-one"),
        ("post-one", "0-one"),
        ("post-one", "late-one"),
        ("post-one", "wait-one"),
        ("post-two", "post-one"),
        ("post-thin", "post-one"),
    ]:
        if name in available and baseline in available:
            print("delta mean min max earlier", name, baseline, paired(data, name, baseline))
    if "1-one" in available:
        gaps = [
            r["ms"][0] - r["phases"]["sent"][-1]
            for c in data["cases"]
            for r in c["results"]["1-one"]
        ]
        print("1-one hot first minus last sent (approx ms)", [round(t, 3) for t in gaps])


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        report(json.loads(Path(path).read_text()))
