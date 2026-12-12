"""How frequent is the capacity gap on the historical unmodified B64 trace?"""

import csv
import sys
from statistics import median
from pathlib import Path

from capacity import capacity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "proposal"))
from infer import replay


def windows(trace, length, front, deep):
    for t in range(len(trace) - length + 1):
        groups = trace[t : t + length]
        if min(map(len, groups)) < 16:
            continue
        early = [front - 16 * len(g) for g in groups]
        demand = [sum(min(m + 3, 16) for i, r, m, y in g) for g in groups]
        late = [deep - 1 - x for x in demand]
        if min(early + late) < 1:
            continue
        uniform, omniscient, carry = capacity(early, late)
        # A signal available BEFORE this step: carry forward the previous
        # mean per-live-lane reservation. First step has no window history.
        forecast = [min(early[0], max(0, deep - 1 - 12 * len(groups[0])))]
        for k in range(1, length):
            predicted = round(demand[k - 1] * len(groups[k]) / len(groups[k - 1]))
            forecast.append(min(early[k], max(0, deep - 1 - predicted)))
        missed = sum(q > d for q, d in zip(forecast, late))
        yield uniform, omniscient, carry, missed


def main():
    trace, _ = replay()
    out = []
    for length in [4, 8, 12, 16, 24]:
        for front in [384, 416, 448, 480, 512, 544]:
            for deep in [320, 352, 384, 416, 448]:
                cases = list(windows(trace, length, front, deep))
                if not cases:
                    continue
                result = dict(
                    rounds=length,
                    front=front,
                    deep=deep,
                    count=len(cases),
                    carry_gt_uniform=sum(y > u for u, a, y, m in cases),
                    carry_gt_oracle=sum(y > a for u, a, y, m in cases),
                    median_pct_vs_uniform=round(
                        median(100 * (y / u - 1) for u, a, y, m in cases), 3
                    ),
                    median_pct_vs_oracle=round(
                        median(100 * (y / a - 1) for u, a, y, m in cases), 3
                    ),
                    max_pct_vs_oracle=round(max(100 * (y / a - 1) for u, a, y, m in cases), 3),
                    previous_overflow_windows=sum(m > 0 for u, a, y, m in cases),
                )
                out.append(result)
                if length == 12 and deep == 384:
                    print(result)
    with (ROOT / "evidence" / "windows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
