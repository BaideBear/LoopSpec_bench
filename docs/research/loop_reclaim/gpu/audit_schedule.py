"""Audit arrivals, packet counts, fast-path use and warmed graphs for SGLang."""

from collections import Counter
import json
from pathlib import Path
from statistics import median, mean
import sys


def validate(row, cfg, method, *, warm=False):
    n, limit = cfg["batch"], cfg["tokens"]
    assert row["scheduled"] == [(i // cfg["wave"]) * cfg["interval_ms"] for i in range(n)]
    ingress = row["ingress"]
    assert len(ingress) == n and all(t >= d for t, d in zip(ingress, row["scheduled"]))
    assert sorted(ingress) == ingress
    delivered = [0] * n
    stamps = [[] for _ in range(n)]
    last = 0
    for t, packet in row["packets"]:
        assert t > last and packet and len({i for i, c in packet}) == len(packet)
        last = t
        for i, c in packet:
            assert 0 <= i < n and 1 <= c <= 32 and t >= ingress[i]
            delivered[i] += c
            stamps[i].append(t)
    assert delivered == [limit] * n
    batches = row["batches"]
    now = 0
    for kind, size, t in batches:
        assert kind in ("extend", "decode") and 1 <= size <= 32 and t > now
        now = t
    assert now >= last
    counts = Counter()
    for live, fused, mode in row["actions"]:
        assert 1 <= live <= 32 and mode in ("fallback", "one", "two", method)
        if mode == method:
            assert not fused and live == 32
        elif mode == "two":
            assert live <= 4
        counts[("fused_" if fused else "pure_") + mode] += 1
    assert counts == Counter(
        {k: v for k, v in row["counts"].items() if not k.startswith("prefill_")}
    )
    assert row["free"] > 0
    if not warm:
        assert row["graphs_before"] == row["graphs_after"], "capture in timed pass"
    return dict(
        last_ms=last,
        tps=1000 * n * limit / last,
        ttft=mean(v[0] - d for v, d in zip(stamps, row["scheduled"])),
        finish=mean(v[-1] - d for v, d in zip(stamps, row["scheduled"])),
        peak_gap=mean(max((b - a for a, b in zip(v, v[1:])), default=0) for v in stamps),
        dispatch=mean(t - d for t, d in zip(ingress, row["scheduled"])),
        fast_steps=counts["pure_" + method],
        fused_steps=sum(1 for _, f, m in row["actions"] if f and m != "fallback"),
    )


def audit(data):
    cfg = data["config"]
    methods = cfg["methods"].split(",")
    assert data["deterministic"] and len(data["lengths"]) == cfg["batch"]
    assert set(methods) == set(data["warm"]) == set(data["results"])
    assert data["order"] == [methods if i % 2 == 0 else methods[::-1] for i in range(cfg["pairs"])]
    all_rows = list(data["warm"].values()) + sum(data["results"].values(), [])
    assert len(set(r["free"] for r in all_rows)) == 1
    hashes = {r["sha"] for r in all_rows}
    assert len(hashes) == 1 and data["target_disagreements"] == {next(iter(hashes)): []}
    out = {}
    for key in methods:
        validate(data["warm"][key], cfg, key, warm=True)
        rows = [validate(r, cfg, key) for r in data["results"][key]]
        assert len(rows) == cfg["pairs"] > 0
        out[key] = {k: round(median(x[k] for x in rows), 2) for k in rows[0]}
    return out


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(file, audit(json.loads(Path(file).read_text())))
