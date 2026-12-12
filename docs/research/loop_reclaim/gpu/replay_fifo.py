"""Rebuild a closed FIFO from all-prefix single-block measurements on cluster CPU.

Counters are paths, not latency estimates. A separate break-even test uses
observed service prices for prefill and tail shapes only. No queue time is
reported for an unmeasured graph width.
"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, mean
import json
import sys

from audit_refill import audit
from audit_table import ranked


def allocate(mode, states, remaining, budget):
    n = len(states)
    assert n <= budget <= 16 * n
    if mode == "flat":
        q, r = divmod(budget, n)
        return [q + int(j < r) for j in range(n)]
    assert mode == "draft"
    widths = [1] * n
    for _, i, _ in ranked(states, remaining)[: budget - n]:
        widths[i] += 1
    return widths


def path(data, mode, budget):
    cfg = data["config"]
    n, cap, limit = cfg["requests"], cfg["batch"], cfg["tokens"]
    rows = data["prefix_table"]["transitions"]
    issued = [0] * n
    events = []
    idx = 0
    slots = {}
    while idx < n or slots:
        if idx < n and len(slots) < cap:
            free = [j for j in range(cap) if j not in slots]
            k = min(n - idx, len(free), cfg["prefill"])
            while k:
                need = sum(data["lengths"][idx : idx + k]) + 6 - k + 1
                shape = next((s for s in data["slabs"] if s >= need), None)
                if shape is not None:
                    break
                k -= 1
            assert k > 0
            owners = free[:k]
            ids = list(range(idx, idx + k))
            slots.update(zip(owners, ids))
            idx += k
            kind = "prefill"
            commits = [1] * k
            widths = None
        else:
            owners = sorted(slots)
            ids = [slots[s] for s in owners]
            live = len(ids)
            shape = next((s for s in (1, 2, 4, 8, 12, 16) if s >= live), live)
            states = [rows[i][issued[i] - 1] for i in ids]
            rem = [limit - issued[i] for i in ids]
            if live == cap and mode != "native":
                widths = allocate(mode, states, rem, budget)
                kind = mode
            else:
                widths = [16] * live
                kind = "one"
            commits = [min(s[0], w) for s, w in zip(states, widths, strict=True)]
        events.append(
            dict(requests=ids, slots=owners, shape=shape, commits=commits, kind=kind, widths=widths)
        )
        for i, c, s in zip(ids, commits, owners, strict=True):
            issued[i] += c
            assert 0 < issued[i] <= limit
            if issued[i] == limit:
                del slots[s]
    assert issued == [limit] * n
    return events


def verify(data):
    """Check trajectory, not merely packet totals or epochs."""
    audit(data)
    confirmed = []
    for name, trace in data["results"].items():
        if any(e["kind"] in ("two", "splice") for e in trace["events"]):
            continue
        if name in ("switch", "one", "two"):
            policy, budget = "native", 16 * data["config"]["batch"]
        else:
            policy, _, budget = name.split("-")
            policy = "draft" if policy == "defer" else policy
        events = path(data, policy, int(budget))
        assert len(events) == len(trace["events"]), name
        for a, b in zip(events, trace["events"], strict=True):
            for k in ("requests", "slots", "shape", "commits"):
                assert a[k] == b[k], (name, k)
            if "widths" in b:
                assert a["widths"] == b["widths"]
        confirmed.append(name)
    return sorted(confirmed)


def key(e, cap):
    if e["kind"] == "prefill":
        return ("prefill", e["shape"])
    if len(e["requests"]) == cap:
        return ("full", cap)
    return ("tail", e["shape"])


def sweep(data, budgets):
    confirmed = verify(data)
    cfg = data["config"]
    cap = cfg["batch"]
    prices = defaultdict(list)
    full = []
    anchor = "draft-256-256"
    for name, r in data["results"].items():
        if name not in confirmed:
            continue
        for stamps in r["ms"]:
            for e, t, prev in zip(r["events"], stamps, [0] + stamps[:-1], strict=True):
                k = key(e, cap)
                if k[0] != "full":
                    prices[k].append(t - prev)
                elif name == anchor:
                    full.append(t - prev)
    price = {k: median(x) for k, x in prices.items()}

    def stats(mode, budget):
        events = path(data, mode, budget)
        counts = Counter(key(e, cap) for e in events)
        busy = counts.pop(("full", cap))
        quota = [e for e in events if key(e, cap)[0] == "full"]
        missing = [k for k in counts if k not in price]
        other = None if missing else sum(counts[k] * price[k] for k in counts)
        return dict(
            mode=mode,
            budget=budget,
            full=busy,
            tokens=sum(sum(e["commits"]) for e in quota),
            prefill=sum(s * v for (k, s), v in counts.items() if k == "prefill"),
            tail=sum(v for (k, s), v in counts.items() if k == "tail"),
            tail_rows=sum(16 * s * v for (k, s), v in counts.items() if k == "tail"),
            other=other,
            missing=missing,
        )

    base = stats("draft", 256)
    full_price = mean(full) if full and anchor in confirmed else None
    candidates = []
    for b in budgets:
        for mode in ("flat", "draft"):
            item = stats(mode, b)
            threshold = None
            if full_price and base["other"] is not None and item["other"] is not None:
                threshold = (base["other"] + base["full"] * full_price - item["other"]) / item[
                    "full"
                ]
            item.pop("other")
            item["break_even_ms"] = None if threshold is None else round(threshold, 2)
            candidates.append(item)
    return dict(
        reproduced=confirmed,
        full_256_ms=None if full_price is None else round(full_price, 2),
        candidates=candidates,
    )


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        data = json.loads(Path(filename).read_text())
        result = sweep(data, [96, 128, 160, 192, 224, 256, 288, 320, 384])
        print(filename, result["reproduced"], result["full_256_ms"])
        for item in result["candidates"]:
            print(json.dumps(item, separators=(",", ":")))
