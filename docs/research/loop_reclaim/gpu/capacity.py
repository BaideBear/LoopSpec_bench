"""Trace-conditional feasibility of carrying prompt activations past shallow verification.

All capacities are token rows, not time. No arrival-time or GPU speed predictions.
"""

from pathlib import Path
import csv
import itertools
import json


def capacity(shallow, deep):
    if len(shallow) != len(deep) or not shallow or min(shallow + deep) < 0:
        raise ValueError("need two equally long, nonnegative capacity vectors")
    h = y = 0
    for a, b in zip(shallow, deep):
        h += a
        y = min(h, y + b)
    bound = min(sum(shallow[:j]) + sum(deep[j:]) for j in range(len(deep) + 1))
    aligned = sum(min(a, b) for a, b in zip(shallow, deep))
    uniform = len(deep) * min(shallow + deep)
    assert uniform <= aligned <= y == bound
    return uniform, aligned, y


def enumerate_plans(a, b):
    # Independent exhaustive DP used only on tiny schedules.
    states = {(0, 0)}
    for f, d in zip(a, b):
        states = {
            (h + x, y + z)
            for h, y in states
            for x in range(f + 1)
            for z in range(min(d, h + x - y) + 1)
        }
    return max(y for h, y in states)


def self_test():
    checked = 0
    for n in range(1, 5):
        for row in itertools.product(range(3), repeat=2 * n):
            a, b = row[:n], row[n:]
            assert capacity(a, b)[2] == enumerate_plans(a, b)
            checked += 1
    assert capacity([4, 4], [1, 7]) == (2, 5, 8)
    assert capacity([4, 4], [7, 1]) == (2, 5, 5)
    return checked


def evidence(folder):
    rows = []
    for path in sorted(folder.glob("long*.json")):
        d = json.loads(path.read_text())
        cfg = d["config"]
        n = cfg["active"]
        case = d["results"]["physical" if cfg.get("knee") else "aligned"]
        v = [r["verify"] for r in case["diagnostics"]["decisions"]]
        p = cfg["tile"] * cfg["rounds"]
        for f, c in [(512, 384), (512, 352), (480, 384), (512, 416)]:
            shallow = [f - 16 * n] * len(v)
            deep = [c - 1 - x for x in v]
            u, a, y = capacity(shallow, deep)
            # Also audit a uniformly paced shallow phase vs. max early supply.
            fixed = (
                capacity([cfg["tile"]] * len(v), deep)[2] if cfg["tile"] <= min(shallow) else None
            )
            rows.append(
                dict(
                    source=path.name,
                    front=f,
                    deep=c,
                    prompt=p,
                    uniform=u,
                    clairvoyant_aligned=a,
                    online_carry=y,
                    carry_minus_aligned=y - a,
                    uniform_release_unfinished=p - fixed if fixed is not None else "infeasible",
                    min_unfinished=max(0, p - y),
                )
            )
    return rows


if __name__ == "__main__":
    print("DP schedules", self_test())
    folder = Path(__file__).resolve().parent.parent / "evidence"
    rows = evidence(folder)
    with (folder / "capacity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if (r["front"], r["deep"]) == (512, 384):
            print(r)
