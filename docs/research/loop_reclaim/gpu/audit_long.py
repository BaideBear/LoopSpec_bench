"""CPU audit of causal frontiers, equal work, graph shapes and paired timings."""

import argparse
import json
from pathlib import Path
from statistics import median


def audit(path):
    data = json.loads(Path(path).read_text())
    cfg = data["config"]
    n, tile, rounds = [cfg[k] for k in ("active", "tile", "rounds")]
    assert data["deterministic"]
    base = data["results"]["physical" if cfg.get("knee") else "aligned"]
    ref = base["diagnostics"]
    baseline = base["samples"]
    print(Path(path).name, ref["sha"][:12], ref["committed"])
    for method, item in data["results"].items():
        d = item["diagnostics"]
        assert d["sha"] == ref["sha"] and d["committed"] == ref["committed"]
        assert d["first_matches"] and not item["target_disagreements"]
        assert len(d["decisions"]) == rounds
        assert len(item["samples"]) == len(baseline) == cfg["pairs"]
        pos = prev = 0
        front = set()
        deep = set()
        waste = 0
        for j, (r, b) in enumerate(zip(d["decisions"], ref["decisions"])):
            assert r["verify"] == b["verify"] and r["commit"] == b["commit"]
            assert n <= r["verify"] <= 16 * n
            assert r["prefill"] > 0 and r["done"] == pos + r["prefill"]
            assert r["done"] <= r["ready"] and r["ready"] > prev
            idle = r["cap"] - r["prefill"] - r["verify"]
            assert idle >= 0
            if item["plan"][1] is None:
                assert r["done"] == r["ready"]
            elif j + 1 < rounds:
                assert r["cap"] == item["plan"][1]
                assert r["prefill"] == min(r["ready"] - pos, r["cap"] - r["verify"])
            waste += idle
            front.add(r["ready"] - prev)
            deep.add(r["cap"])
            pos, prev = r["done"], r["ready"]
        assert pos == prev == tile * rounds
        samples = item["samples"]
        assert all(len(s["ms"]) == rounds and min(s["ms"]) > 0 for s in samples)
        wall = median(s["wall_ms"] for s in samples)
        peak = median(max(s["ms"]) for s in samples)
        delta = [max(x["ms"]) - max(y["ms"]) for x, y in zip(samples, baseline)]
        print(
            method,
            "front",
            sorted(front),
            "deep",
            sorted(deep),
            "waste",
            waste,
            "wall",
            round(wall, 2),
            "peak",
            round(peak, 2),
            "delta",
            round(median(delta), 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    for path in parser.parse_args().paths:
        audit(path)
