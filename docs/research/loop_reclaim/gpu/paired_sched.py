"""Paired decomposition for the specific 48-request SGLang burst.

Require the same batch shapes, requests and emitted lengths, then account
for the stash: the decode after a fused prefill only publishes the result.
"""

import json
from pathlib import Path
from statistics import mean, median
import sys
from audit_schedule import audit


def breakdown(row):
    costs = dict(first=0, full=0, fused=0, tail=0)
    calls = dict.fromkeys(costs, 0)
    actions = iter(row["actions"])
    batches = row["batches"]
    assert batches[0][:2] == ["extend", 32]
    costs["first"] = prev = batches[0][2]
    calls["first"] = 1
    i = 1
    for live, fused, mode in actions:
        assert mode != "fallback"
        phase, n, t = batches[i]
        if fused:
            assert phase == "extend" and live + n <= 32
            i += 1
            phase, count, t = batches[i]
            assert phase == "decode" and count == live + n
            group = "fused"
        else:
            assert phase == "decode" and n == live
            group = "full" if live == 32 else "tail"
        calls[group] += 1
        costs[group] += t - prev
        prev = t
        i += 1
    assert i == len(batches) and abs(sum(costs.values()) - batches[-1][-1]) < 1e-4
    return calls, costs


def compare(data, reference):
    audit(data)
    assert data["input_sha"] == reference["input_sha"]
    assert data["target_disagreements"] == reference["target_disagreements"]
    assert data["lengths"] == reference["lengths"]
    methods = data["results"]
    assert set(methods) == {"switch", "draft-256-256"}
    base = methods["switch"][0]
    shape = lambda x: [e[:2] for e in x["batches"]]
    packets = lambda x: [e[1] for e in x["packets"]]
    calls, _ = breakdown(base)
    out = {}
    for method, rows in methods.items():
        prices = []
        for r in rows:
            assert shape(r) == shape(base) and packets(r) == packets(base)
            assert [(a, b) for a, b, k in r["actions"]] == [(a, b) for a, b, k in base["actions"]]
            counts, values = breakdown(r)
            assert counts == calls
            prices.append(values)
        out[method] = {k: median(p[k] for p in prices) for k in calls}

    def paired(k):
        return out["switch"][k] - out["draft-256-256"][k]

    def arrivals(series):
        return {i: t for t, packet in series["packets"] for i, c in packet}

    x, y = ([arrivals(r) for r in runs] for runs in (methods["switch"], methods["draft-256-256"]))
    gains = [
        median(a[i] for a in x) - median(b[i] for b in y) for i in range(data["config"]["batch"])
    ]
    return dict(
        calls=calls,
        wall_ms={m: {k: round(v, 2) for k, v in costs.items()} for m, costs in out.items()},
        saved_ms={k: round(paired(k), 2) for k in calls},
        packets=len(packets(base)),
        earlier=sum(t > 0 for t in gains),
        mean_saved_ms=round(mean(gains), 2),
    )


if __name__ == "__main__":
    print(json.dumps(compare(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])), indent=2))
