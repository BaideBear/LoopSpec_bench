"""Replay chain scheduling, feasible branch widths and timing from cluster JSON."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys


def audit(data):
    cfg = data["config"]
    n = cfg["batch"]
    target = cfg["tokens"]
    assert data["deterministic"]
    results = data["results"]
    assert set(results) == set(cfg["methods"].split(","))
    sigs = {v["sha"] for v in results.values()}
    assert len(sigs) == 1 and data["target_disagreements"] == {next(iter(sigs)): []}
    summary = {}
    for name, v in results.items():
        policy = name.startswith(("splice-", "surplus-"))
        if policy:
            _, k, cap = name.split("-")
            k, cap = int(k), int(cap)
        marks = v["emissions"]
        total = [0] * n
        completed = []
        combo = Counter()
        second = above = extended = 0
        for j, e in enumerate(marks):
            active = [i for i, q in enumerate(total) if q < target]
            live = len(active)
            size = next((x for x in (1, 2, 4, 8, 12, 16) if live <= x), live)
            assert e["live"] == live > 0 and e["shape"] == size
            count = e["gated"]
            assert 0 <= count <= sum(target - total[i] >= 32 for i in active)
            eligible = policy and size == n
            use_two = name == "two" or eligible or (name != "one" and live <= cfg["switch"])
            if not use_two:
                assert count == 0
            take = eligible and count >= k
            if eligible and name.startswith("surplus"):
                m = e["preview"]
                rem = [target - total[i] for i in active]
                assert len(m) == live and all(0 <= a <= 15 for a in m)
                assert count == sum(a >= 8 and r >= 32 for a, r in zip(m, rem))
                strong = sum(a >= 14 and r >= 32 for a, r in zip(m, rem))
                occupied = size - live + sum(min(16, a + 3, r) for a, r in zip(m, rem))
                take = take and strong * 3 >= k * 2 and occupied + 6 * k <= cap
            if name.startswith("draft-") and size == n:
                kind = "draft"
            elif take:
                kind = "splice"
            elif use_two and not eligible and count * 2 >= live:
                kind = "two"
            else:
                kind = "one"
            assert kind == e["kind"]
            combo[kind] += 1
            row = e["commits"]
            assert len(row) == n
            if kind == "draft":
                _, f, d = name.split("-")
                front, w = e["front"], e["widths"]
                assert front == w and len(w) == n and sum(w) == int(f) == int(d)
                assert all(1 <= b <= 16 for b in w)
                assert all(row[i] <= w[lane] for lane, i in enumerate(active))
            if kind == "splice":
                w, selected, cut = e["widths"], e["selected"], e["cut"]
                assert len(w) == len(cut) == size and sum(w) == cap
                assert len(set(selected)) == len(selected) == len(e["second_match"]) == k
                assert all(0 <= m <= 15 for m in e["second_match"])
                assert all(1 <= p <= 16 for p in cut)
                assert all(
                    0 <= s < live and cut[s] >= 9 and target - total[active[s]] >= 32
                    for s in selected
                )
                for lane, r in enumerate(w):
                    assert 1 <= r <= (cut[lane] + 16 if lane in selected else 16)
                assert all(row[i] <= w[h] for h, i in enumerate(active))
                for h in selected:
                    y = row[active[h]]
                    second += max(y - cut[h], 0)
                    extended += int(y > cut[h])
                    above += max(y - 16, 0)
            for i, c in enumerate(row):
                if total[i] == target:
                    assert c == 0
                else:
                    assert 1 <= c <= min(target - total[i], 16 if kind in ("one", "draft") else 32)
                    if target - total[i] < 32:
                        assert c <= 16
                    total[i] += c
                    if total[i] == target:
                        completed.append(j)
        assert total == [target] * n and len(completed) == n
        samples = v["ms"]
        assert len(samples) == cfg["pairs"]
        for ts in samples:
            assert len(ts) == len(marks) and all(x > y for x, y in zip(ts, [0] + ts[:-1]))
        last = median(ts[-1] for ts in samples)
        done = median(mean(ts[j] for j in completed) for ts in samples)
        user = median(
            sum(t * sum(e["commits"]) for t, e in zip(ts, marks)) / (n * target) for ts in samples
        )
        gap = median(max(x - y for x, y in zip(ts, [0] + ts)) for ts in samples)
        summary[name] = dict(
            calls=dict(combo),
            rounds=len(marks),
            last_ms=round(last, 2),
            mean_finish_ms=round(done, 2),
            mean_token_ms=round(user, 2),
            max_gap_ms=round(gap, 2),
            followed=extended,
            second_rows=second,
            over16=above,
        )
    return summary


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        for name, record in audit(json.loads(Path(path).read_text())).items():
            print(name, record)
