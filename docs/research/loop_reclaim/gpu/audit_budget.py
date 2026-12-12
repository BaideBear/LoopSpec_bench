"""CPU-only checks of row budgets, compaction and full-length decode timing."""

import json
from pathlib import Path
from statistics import mean, median
import sys


def audit(data):
    cfg = data["config"]
    n, tokens, rounds = cfg["batch"], cfg["tokens"], cfg["rounds"]
    assert data["deterministic"] and len(data["lengths"]) == n
    assert set(cfg["methods"].split(",")) == set(data["results"])
    signatures = {x["sha"] for x in data["results"].values()}
    assert len(signatures) == 1 and data["target_disagreements"] == {next(iter(signatures)): []}
    result = {}
    for name, v in data["results"].items():
        native = name == "native"
        if not native:
            _, f, d = name.split("-")
            f, d = int(f), int(d)
        total = [0] * n
        assert len(v["counts"]) == len(v["tail"]) + rounds
        extra = sum(x > 16 for x in v["tail"]) if cfg.get("sustain") else 0
        assert len(v["widths"]) == (0 if native else rounds + extra)
        completed = []
        for j, row in enumerate(v["counts"]):
            assert len(row) == n
            if not native and j < rounds + extra:
                a, b = v["widths"][j]
                assert len(a) == len(b) == n and sum(a) == f and sum(b) == d
                assert all(1 <= y <= x <= 16 and c <= y for c, x, y in zip(row, a, b))
            if j >= rounds:
                assert v["tail"][j - rounds] == sum(k < tokens for k in total) > 0
            for i, c in enumerate(row):
                if total[i] == tokens:
                    assert c == 0
                else:
                    assert 1 <= c <= min(16, tokens - total[i])
                    total[i] += c
                    if total[i] == tokens:
                        completed.append(j)
        assert total == [tokens] * n and len(completed) == n
        measured = v["ms"]
        assert len(measured) == cfg["pairs"]
        for times in measured:
            assert len(times) == len(v["counts"]) and all(
                x > y for x, y in zip(times, [0] + times[:-1])
            )
        initial = sum(map(sum, v["counts"][:rounds]))
        busy = median(t[rounds - 1] for t in measured)
        full = median(t[-1] for t in measured)
        user = median(mean(t[j] for j in completed) for t in measured)
        peak = median(max(x - y for x, y in zip(t[:rounds], [0] + t)) for t in measured)
        result[name] = dict(
            initial=initial,
            ms=round(busy, 2),
            peak=round(peak, 2),
            rate=round(initial * 1000 / busy, 2),
            mean_finish=round(user, 2),
            last_finish=round(full, 2),
            tail=len(v["tail"]),
        )
    return result


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f)
        for k, v in audit(json.loads(Path(f).read_text())).items():
            print(k, v)
