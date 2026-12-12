"""Compare progress in equal rounds to progress in equal wall time.
No extrapolation after the final observed packet.
"""

from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean, median
import sys

from audit_budget import audit


def compare(data):
    audit(data)
    cfg = data["config"]
    k, n = cfg["rounds"], cfg["batch"]
    methods = data["results"]
    reference = methods["native"]

    def cumulative(item):
        return [list(accumulate(col)) for col in zip(*item["counts"][:k])]

    base = cumulative(reference)
    duration = median(t[k - 1] for t in reference["ms"])
    out = {}
    for name, v in methods.items():
        actual = cumulative(v)
        deltas = [[a - b for a, b in zip(native, changed)] for native, changed in zip(base, actual)]
        lag = [sum(max(0, x) for x in col) for col in zip(*deltas)]
        lead = [sum(max(0, -x) for x in col) for col in zip(*deltas)]
        # Use every packet, including any native tail time in the matched window.
        through = []
        latencies = []
        for times, ref_times in zip(v["ms"], reference["ms"]):
            end = bisect_right(times, ref_times[k - 1])
            assert end < len(times)
            through.append(sum(sum(row) for row in v["counts"][:end]))
            # Average time to deliver a uniformly sampled output token. Includes
            # repeated timestamps for all tokens sent as part of a verified packet.
            latencies.append(
                sum(t * sum(row) for t, row in zip(times, v["counts"])) / (n * cfg["tokens"])
            )
        out[name] = dict(
            lag_area=sum(lag),
            max_lag=max(lag),
            final_lag=lag[-1],
            final_lead=lead[-1],
            max_lane_lag=max(0, max(map(max, deltas))),
            end_ms=round(duration, 2),
            tokens_at_end=median(through),
            mean_token_time=round(median(latencies), 2),
        )
    return out


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(file)
        for name, result in compare(json.loads(Path(file).read_text())).items():
            print(name, result)
