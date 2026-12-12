"""Best single-request greedy routes consistent with measured single-block steps.

One action emits between one and the measured full commitment count by
shortening the causal verification input. This offline oracle cannot see
unprobed prefixes unless an all-prefix table was explicitly collected.
"""

from collections import defaultdict
from pathlib import Path
import json
import sys

from audit_budget import audit as audit_budget
from audit_chain import audit as audit_chain
from audit_refill import audit as audit_refill


def packets(record):
    if "counts" in record:
        for j, row in enumerate(record["counts"]):
            w = record["widths"][j][1] if j < len(record["widths"]) else [16] * len(row)
            yield "one", [(i, x, y) for i, (x, y) in enumerate(zip(row, w, strict=True)) if x]
    elif "emissions" in record:
        for e in record["emissions"]:
            active = [(i, c) for i, c in enumerate(e["commits"]) if c]
            w = e.get("widths", [16] * len(active))
            yield e["kind"], [(i, c, w[j]) for j, (i, c) in enumerate(active)]
    else:
        for e in record["events"]:
            width = e.get("widths", [16] * len(e["requests"]))[: len(e["requests"])]
            yield e["kind"], list(zip(e["requests"], e["commits"], width, strict=True))


def collect(sources):
    maps = None
    for data in sources:
        cfg = data["config"]
        first = next(iter(data["results"].values()))
        family = "refill" if "events" in first else ("chain" if "emissions" in first else "budget")
        {"refill": audit_refill, "chain": audit_chain, "budget": audit_budget}[family](data)
        n = cfg.get("requests", cfg["batch"])
        start = int(family == "refill")
        limit = cfg["tokens"]
        signature = (family, n, limit, data["input_sha"], first["sha"])
        if maps is None:
            expected = signature
            maps = [defaultdict(list) for _ in range(n)]
        assert signature == expected
        for record in data["results"].values():
            pos = [0] * n
            for kind, group in packets(record):
                for i, c, w in group:
                    if kind in ("one", "draft", "flat", "defer"):
                        maps[i][pos[i]].append((w, c))
                    pos[i] += c
            assert pos == [limit] * n
        if cfg.get("prefix_table"):
            for m, rows in zip(maps, data["prefix_table"]["transitions"], strict=True):
                for p, (k, _) in enumerate(rows, 1):
                    m[p].append((16, k))
    return maps, start, limit


def routes(observed, start, limit):
    # If the step was cut off exactly at w then only c <= true demand
    # is established. Use the largest supported c, never guess the rest.
    cuts = {p: max(c for w, c in samples) for p, samples in observed.items()}
    assert all(
        1 <= c <= min(w, 16, limit - p) and min(cuts[p], w) == c
        for p, samples in observed.items()
        for w, c in samples
    )
    steps = {limit: 0}
    successor = {}
    for p in sorted(cuts, reverse=True):
        valid = [q for q in range(p + 1, p + cuts[p] + 1) if q in steps]
        if not valid:
            continue
        best = min(valid, key=lambda q: (steps[q], -q))
        steps[p] = 1 + steps[best]
        successor[p] = best

    def walk(optimal):
        p = start
        counts = []
        while p < limit:
            if not optimal:
                # Need a fully identified native path for this comparison.
                assert p in cuts and (
                    cuts[p] == 16 or p + cuts[p] == limit or any(w > c for w, c in observed[p])
                )
            k = successor[p] - p if optimal else cuts[p]
            assert 1 <= k <= cuts[p]
            counts.append(k)
            p += k
        return counts

    native = walk(False)
    shorter = walk(True)
    assert len(shorter) == steps[start] <= len(native)
    return native, shorter


def summary(sources):
    maps, start, limit = collect(sources)
    rows = [routes(m, start, limit) for m in maps]
    observed = sum(len(m) for m in maps)
    possible = len(maps) * (limit - start)
    examples = [
        dict(request=i, full=a, short=b) for i, (a, b) in enumerate(rows) if len(a) > len(b)
    ]
    return dict(
        observed=observed,
        possible=possible,
        complete=observed == possible,
        requests=len(rows),
        improved=len(examples),
        total=[sum(len(x) for x in column) for column in zip(*rows)],
        longest=[max(len(x) for x in column) for column in zip(*rows)],
        examples=examples[:1],
    )


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        result = summary([json.loads(Path(p).read_text()) for p in spec.split(",")])
        print(spec, json.dumps(result, separators=(",", ":")))
