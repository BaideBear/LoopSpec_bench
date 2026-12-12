"""Validate cached one-block transitions against timed FIFO paths on cluster CPU."""

import math
import json
import struct
from pathlib import Path
import sys


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def ranked(states, remaining):
    # Scores already include the per-position 0.05 increment. Compute the
    # same FP32 pressure at a nearly exhausted position as the graph.
    return sorted(
        (x if j < r else f32(x + 10000), i, j)
        for i, ((_, scores), r) in enumerate(zip(states, remaining, strict=True))
        for j, x in enumerate(scores, 1)
    )


def check_topk(states, remaining, widths):
    costs = ranked(states, remaining)
    chosen = []
    ignored = []
    for x, i, j in costs:
        (chosen if j < widths[i] else ignored).append(x)
    assert len(chosen) == sum(widths) - len(widths)
    assert not chosen or not ignored or chosen[-1] <= ignored[0], "non-minimal prefix costs"
    return int(bool(chosen and ignored and chosen[-1] == ignored[0]))


def check_table(data):
    cfg = data["config"]
    total, limit = cfg["requests"], cfg["tokens"]
    table = data["prefix_table"]
    assert cfg["prefix_table"] and cfg["batch"] == 32 and table["version"] == 1
    assert table["input_sha"] == data["input_sha"]
    assert {r["sha"] for r in data["results"].values()} == {table["output_sha"]}
    assert data["target_disagreements"] == {table["output_sha"]: []}
    rows = table["transitions"]
    assert len(rows) == total and table["future_pages_checked"] == total * (limit - 1)
    for row in rows:
        assert len(row) == limit - 1
        for j, (m, scores) in enumerate(row, 1):
            assert type(m) is int and 1 <= m <= min(limit - j, 16)
            assert len(scores) == 15 and all(
                math.isfinite(x) and x > y for x, y in zip(scores, [0] + scores)
            )
    checks = {}
    for key, record in data["results"].items():
        issued = [0] * total
        single = multi = ranking = ties = 0
        for e in record["events"]:
            req = e["requests"]
            if e["kind"] == "prefill":
                assert all(issued[i] == 0 for i in req)
            elif e["kind"] in ("two", "splice"):
                # One-block records do not encode another speculative path.
                # Advance using measured counts and exclude it from our checks.
                multi += len(req)
            else:
                assert all(0 < issued[i] < limit for i in req)
                states = [rows[i][issued[i] - 1] for i in req]
                rem = [limit - issued[i] for i in req]
                widths = e.get("widths", [16] * len(req))
                assert [min(w, s[0]) for w, s in zip(widths, states, strict=True)] == e[
                    "commits"
                ], (key, single)
                single += len(req)
                if e["kind"] in ("draft", "defer"):
                    ties += check_topk(states, rem, widths)
                    ranking += 1
            for i, c in zip(req, e["commits"], strict=True):
                issued[i] += c
        assert issued == [limit] * total
        checks[key] = dict(
            verified_single=single, excluded_multi=multi, topk_steps=ranking, ties=ties
        )
    return checks


if __name__ == "__main__":
    from audit_refill import audit

    for path in sys.argv[1:]:
        d = json.loads(Path(path).read_text())
        audit(d)
        print(path, check_table(d))
