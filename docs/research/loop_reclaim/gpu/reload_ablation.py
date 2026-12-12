"""Post hoc comparisons from actual paired replays, without dispatch overhead."""

import json
import sys
from pathlib import Path
from statistics import mean, median
from audit_reload import audit, metric


def report(data):
    audit(data)
    cfg = data["config"]
    cases = data["cases"]
    lo, hi = cfg["positions"]
    single, thin, double = "stream1", "thin-4-128", "stream2"

    def select(case, kind):
        if kind == "three":
            return single if case["cold"] < lo else thin if case["cold"] < hi else double
        if kind == "no_middle":
            return single if case["cold"] < hi else double
        if kind == "no_full":
            return single if case["cold"] < lo else thin
        if kind == "total_only":
            n = sum(case["lengths"])
            return single if n < lo else thin if n < hi else double
        return kind

    def run(case, kind):
        entries = case["results"][select(case, kind)]

        def med(fn):
            return median(map(fn, entries))

        return [med(lambda r: metric(r, k)) for k in (1, 8, 16, 32)] + [med(lambda r: r["ms"][-1])]

    same = 0
    pairs = 0
    for case in cases:
        for a, b in zip(case["results"]["ladder2"], case["results"]["bytes2"], strict=True):
            pairs += 1
            same += int(a["action"] == b["action"])
    print("agreement", same, pairs)
    print("T1", "T8", "T16", "T32", "last", "mean T1 delta", "cases within 5 ms", "T32 wins")
    for name in [
        single,
        "native2",
        double,
        thin,
        "ladder2",
        "bytes2",
        "no_middle",
        "no_full",
        "total_only",
        "three",
    ]:
        outcomes = [run(c, name) for c in cases]
        baseline = [run(c, single) for c in cases]
        delta = [a[0] - b[0] for a, b in zip(outcomes, baseline)]
        print(
            name,
            *[round(mean(x), 2) for x in zip(*outcomes)],
            round(mean(delta), 2),
            sum(x <= 5 for x in delta),
            sum(a[3] < b[3] for a, b in zip(outcomes, baseline))
        )
    for case in cases:
        print(
            case["index"],
            case["fraction"],
            "first and T32 delta vs stream1",
            {
                name: [round(run(case, name)[i] - run(case, single)[i], 2) for i in (0, 3)]
                for name in [thin, double, "ladder2"]
            },
        )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(json.loads(Path(path).read_text()))
