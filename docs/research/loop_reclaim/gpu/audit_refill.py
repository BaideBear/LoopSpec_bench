"""Replay FIFO eligibility, per-slot ownership, physical graph and token accounting."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys


def check_step(e, name, cfg, remaining):
    n = len(remaining)
    size = next((x for x in (1, 2, 4, 8, 12, 16) if x >= n), n)
    assert e["shape"] == size
    branch = name.startswith(("splice-", "conf-")) and size == cfg["batch"]
    double = name == "two" or branch or (name != "one" and n <= cfg["switch"])
    eligible = [j for j, r in enumerate(remaining) if double and r >= 32]
    gate = e["gated"]
    assert 0 <= gate <= len(eligible)
    take = False
    if branch:
        policy, k, budget = name.split("-")
        k, budget = int(k), int(budget)
        threshold = cfg.get("min_gated")
        if threshold is None:
            threshold = k if policy == "splice" else (k + 1) // 2
        take = len(eligible) >= k and gate >= threshold
    if name.startswith(("draft-", "flat-", "defer-")) and size == cfg["batch"]:
        kind = name.split("-")[0]
    elif take:
        kind = "splice"
    elif double and not branch and gate * 2 >= n:
        kind = "two"
    else:
        kind = "one"
    assert e["kind"] == kind
    widths = [32 if kind == "two" and j in eligible else 16 for j in range(n)]
    if kind in ("draft", "flat", "defer"):
        _, f, d = name.split("-")
        f, d = int(f), int(d)
        widths = e["widths"]
        front = e.get("front", widths)
        assert len(widths) == len(front) == size and sum(widths) == d and sum(front) == f
        assert all(1 <= x <= a <= 16 for x, a in zip(widths, front))
        if kind == "defer":
            assert f == 16 * size > d
        else:
            assert front == widths
        if kind == "flat":
            q, r = divmod(d, size)
            assert widths == [q + (j < r) for j in range(size)]
    elif kind == "splice":
        widths, select, cut = e["widths"], e["selected"], e["cut"]
        assert len(widths) == len(cut) == size and sum(widths) == budget
        assert len(set(select)) == len(select) == len(e["second_match"]) == k
        assert all(0 <= x <= 15 for x in e["second_match"])
        assert all(1 <= x <= 16 for x in cut)
        assert gate == sum(cut[j] >= 9 for j in eligible)
        assert set(select) <= set(eligible)
        scores = cut
        if policy == "conf":
            scores = e["scores"]
            assert len(scores) == size
            assert all((0 <= p <= 1 if j in eligible else p == -1) for j, p in enumerate(scores))
        assert (
            sorted((scores[j] for j in select), reverse=True)
            == sorted((scores[j] for j in eligible), reverse=True)[:k]
        )
        assert all(1 <= w <= (cut[j] + 16 if j in select else 16) for j, w in enumerate(widths))
    assert all(1 <= c <= min(w, r) for c, w, r in zip(e["commits"], widths, remaining))


def replay(data, name):
    cfg = data["config"]
    total, cap, limit = cfg["requests"], cfg["batch"], cfg["tokens"]
    delivered = [0] * total
    packets = [[] for _ in range(total)]
    owners = {}
    idx = 0
    result = data["results"][name]
    events = result["events"]
    prefill = set()
    full = set()
    for t, e in enumerate(events):
        req, slots = e["requests"], e["slots"]
        assert len(req) == len(slots) == len(e["commits"]) > 0
        if idx < total and len(owners) < cap:
            assert e["kind"] == "prefill"
            prefill.add(t)
            free = [j for j in range(cap) if j not in owners]
            k = min(len(free), total - idx, cfg["prefill"])
            while k > 0:
                need = sum(data["lengths"][idx : idx + k]) + 6 - k + 1
                slab = next((s for s in data["slabs"] if s >= need), None)
                if slab is not None:
                    break
                k -= 1
            assert k > 0 and e["shape"] == slab and e["commits"] == [1] * k
            assert req == list(range(idx, idx + k)) and slots == free[:k]
            owners.update(zip(slots, req))
            idx += k
        else:
            assert slots == sorted(owners) and req == [owners[s] for s in slots]
            if len(slots) == cap:
                full.add(t)
            if data.get("schema", 1) >= 2 and e["kind"] in ("draft", "flat", "defer"):
                assert "front" in e
            check_step(e, name, cfg, [limit - delivered[i] for i in req])
        for s, i, c in zip(slots, req, e["commits"], strict=True):
            delivered[i] += c
            packets[i].append(t)
            if delivered[i] == limit:
                del owners[s]
    assert idx == total and not owners and delivered == [limit] * total
    samples = result["ms"]
    assert len(samples) == cfg["pairs"]
    for ts in samples:
        assert len(ts) == len(events) and all(x > y for x, y in zip(ts, [0] + ts[:-1]))

    def estimate(metric):
        return round(median(metric(ts) for ts in samples), 2)

    def sumtime(ts, ids):
        return sum(ts[t] - (ts[t - 1] if t else 0) for t in ids)

    def peak_gaps(ts):
        return [max(ts[b] - ts[a] for a, b in zip(js, js[1:])) for js in packets]

    domains = cfg["datasets"].split(",")
    prefix = sum(sum(events[t]["commits"]) for t in full)
    return dict(
        calls=dict(Counter(e["kind"] for e in events)),
        prefill_rows=sum(events[t]["shape"] for t in prefill),
        last=estimate(lambda ts: ts[-1]),
        output_tps=estimate(lambda ts: 1000 * total * limit / ts[-1]),
        ttft=estimate(lambda ts: mean(ts[p[0]] for p in packets)),
        finish=estimate(lambda ts: mean(ts[p[-1]] for p in packets)),
        domains={
            d: estimate(lambda ts: mean(ts[p[-1]] for p in packets[j :: len(domains)]))
            for j, d in enumerate(domains)
        },
        prefill=estimate(lambda ts: sumtime(ts, prefill)),
        decode=estimate(lambda ts: ts[-1] - sumtime(ts, prefill)),
        full_ms=estimate(lambda ts: sumtime(ts, full)),
        full_ticks=len(full),
        full_tokens=prefix,
        full_decode_tps=estimate(lambda ts: 1000 * prefix / sumtime(ts, full)) if full else None,
        mean_max_gap=estimate(lambda ts: mean(peak_gaps(ts))),
        worst_gap=estimate(lambda ts: max(peak_gaps(ts))),
        finish_ms=[estimate(lambda ts: ts[p[-1]]) for p in packets],
    )


def audit(data):
    cfg = data["config"]
    assert len(data["lengths"]) == cfg["requests"] and data["deterministic"]
    results = data["results"]
    assert set(results) == set(cfg["methods"].split(","))
    assert len(data["order"]) == cfg["pairs"]
    for j, order in enumerate(data["order"]):
        assert sorted(order) == sorted(results)
        if j:
            assert order == data["order"][j - 1][::-1]
    hashes = {r["sha"] for r in results.values()}
    assert len(hashes) == 1 and data["target_disagreements"] == {next(iter(hashes)): []}
    reports = {name: replay(data, name) for name in results}
    for name, run in results.items():
        if not name.startswith("defer-"):
            continue
        d = name.split("-")[2]
        early = results.get(f"draft-{d}-{d}")
        if early is not None:
            # Require matched FIFO schedules and the same deep candidates.
            # With causality and a deterministic drafter this allows attributing
            # the delta solely to the point where the width is reduced.
            assert len(early["events"]) == len(run["events"])
            for a, b in zip(early["events"], run["events"], strict=True):
                if b["kind"] != "defer":
                    assert a == b
                else:
                    assert a["kind"] == "draft" and a["widths"] == b["widths"]
                    assert {**b, "kind": "draft", "front": b["widths"]} == a
    if cfg.get("prefix_table"):
        from audit_table import check_table

        check_table(data)
    return reports


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        summary = audit(json.loads(Path(path).read_text()))
        orig = summary.get("switch", summary.get("draft-192-192", next(iter(summary.values()))))[
            "finish_ms"
        ]
        for name, r in summary.items():
            r["earlier_vs_control"] = sum(a < b for a, b in zip(r.pop("finish_ms"), orig))
            print(name, r)
