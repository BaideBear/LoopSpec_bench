"""CPU-only replay of arrivals, scheduler choices and packet accounting."""

import json
from pathlib import Path
from statistics import median, mean
import sys
from open_policy import TRACES, chunk, deep_cap


def check(sample, data):
    policy = sample["policy"]
    reqs = sample["requests"]
    assert [(r["arrival_ms"], r["prompt"], r["target"]) for r in reqs] == TRACES[
        data["config"]["trace"]
    ]
    time = 0
    prior = job = None
    packets = [list() for _ in reqs]
    generated = [0] * len(reqs)
    active = []
    available = [0, 1]
    nxt = ready = done = index = 0
    gaps = []
    a_counts = []
    assert len(sample["steps"]) == data["config"]["ticks"]
    for step in sample["steps"]:
        poll, send = step["poll_ms"], step["send_ms"]
        assert time <= poll < send
        if job is None and available and nxt < len(reqs) and reqs[nxt]["arrival_ms"] <= poll:
            job = nxt
            nxt += 1
            assert reqs[job]["admit_ms"] == poll
            assert reqs[job]["slot"] == available.pop(0)
            ready = done = index = 0
        visitor = active[0] if active else None
        assert (step["job"], step["visitor"]) == (job, visitor)
        if job is None:
            ready = done = 0
            total = width = 1
        else:
            total = reqs[job]["prompt"]
            width = chunk(policy, total, ready, prior, index)
            index += 1
        assert width in data["graphs"]["fronts"] and width == step["width"]
        ready += width
        assert ready == step["ready"] and ready <= total
        prior = step["verify"]
        cap = deep_cap(policy, ready, total, done, prior)
        assert cap == step["cap"] and cap in data["graphs"]["deeps"]
        assert 18 <= prior <= 288
        end = min(ready, done + cap - prior)
        assert end == step["done"] and done < end and (ready < total or end == total)
        done = end
        if visitor is not None:
            r = reqs[visitor]
            assert len(packets[visitor]) < len(r["emits"])
            stamp, k = r["emits"][len(packets[visitor])]
            assert stamp == send and 1 <= k <= 16
            packets[visitor].append([send, k])
            generated[visitor] += k
            assert generated[visitor] <= r["target"]
            if generated[visitor] == r["target"]:
                active.pop(0)
                available.append(r["slot"])
        if job is not None and done == total:
            packets[job].append([send, 1])
            generated[job] += 1
            active.append(job)
            job = None
        assert len(step["a_counts"]) == 17 and all(1 <= k <= 16 for k in step["a_counts"])
        a_counts.append(step["a_counts"])
        gaps.append(send - time)
        time = send
    assert not active and nxt == len(reqs) and job is None
    assert packets == [r["emits"] for r in reqs] and generated == [r["target"] for r in reqs]
    assert sum(generated) == sample["b_tokens"] and sample["a_tokens"] == sum(map(sum, a_counts))
    assert time == sample["wall_ms"]
    return a_counts, dict(
        wall=time,
        max_gap=max(gaps),
        over200=sum(g > 200 for g in gaps),
        queue=mean(r["admit_ms"] - r["arrival_ms"] for r in reqs),
        ttft=mean(r["emits"][0][0] - r["arrival_ms"] for r in reqs),
        e2e=mean(r["emits"][-1][0] - r["arrival_ms"] for r in reqs),
        visitor_gap=max(b[0] - a[0] for r in reqs for a, b in zip(r["emits"], r["emits"][1:])),
        peak_debt=max(s["ready"] - s["done"] for s in sample["steps"]),
    )


def audit(data):
    cfg = data["config"]
    trace = TRACES[cfg["trace"]]
    assert data["trace"] == list(map(list, trace))
    assert data["deterministic"]
    methods = cfg["policies"].split(",")
    assert sorted((s["policy"], s["rep"]) for s in data["runs"]) == sorted(
        (p, i) for p in methods for i in range(cfg["pairs"])
    )
    results = {m: [] for m in methods}
    ref = data["runs"][0]
    assert data["target_disagreements"] == {ref["sha"]: []}
    for sample in data["runs"]:
        counts, metrics = check(sample, data)
        assert counts == [s["a_counts"] for s in ref["steps"]]
        assert sample["sha"] == ref["sha"]
        results[sample["policy"]].append(metrics)
    return {
        name: {k: round(median(s[k] for s in runs), 2) for k in runs[0]}
        for name, runs in results.items()
    }


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(file)
        for method, summary in audit(json.loads(Path(file).read_text())).items():
            print(method, summary)
