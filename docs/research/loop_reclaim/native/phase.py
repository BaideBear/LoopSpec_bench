"""Cluster-only, causal scheduling replay. One quantum is four recurrent steps.

A 'group' counts distinct (tick, common prefix, next recurrence quartet).
One group would access 4 loops x core layers in a perfect shared-read kernel.
No durations, DRAM counters or actual speculative outputs are inferred here.
"""
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from math import ceil
import argparse
import json

from audit import read


@dataclass
class State:
    arrival: int
    rows: list
    index: int = 0
    depth: int = 0
    token: int | None = None
    ahead: int = 0
    end: int = 0


def replay(traces, arrivals, mode, interval=4, phase=0):
    """Uninterrupted roots. One in-flight child per request, no grandchildren."""
    states = [State(a, rows) for a, rows in zip(arrivals, traces, strict=True)]
    assert states and all(s.rows and s.arrival >= 0 for s in states)
    if mode not in {"ar", "fixed", "group", "wait"} or not 1 <= interval <= 7:
        raise ValueError((mode, interval))
    # 'wait' is a strong non-speculative scheduling control. Delay admission
    # to the next common slot, then apply the same local fixed threshold.
    start = [(s.arrival + (phase - s.arrival) % interval if mode == "wait"
              else s.arrival) for s in states]
    now = groups = rows = launches = accepted = saved = busy = peak = 0
    while not all(s.end for s in states):
        active = []
        for s, admitted in zip(states, start):
            if s.end or now < admitted:
                continue
            record = s.rows[s.index]
            d = s.depth
            assert 0 <= d < 8 and 0 <= s.ahead <= d
            active.append(d)
            may_start = ((mode in {"fixed", "wait"} and d >= interval)
                         or (mode == "group" and (now - phase) % interval == 0))
            if s.token is None and d > 0 and s.index + 1 < len(s.rows) and may_start:
                # Decisions see only the current readout, never the eventual target.
                s.token = record["depths"][str(4 * d)]["argmax"]
                launches += 1
            if s.token is not None:
                assert s.ahead < d
                active.append(s.ahead)
                s.ahead += 1
            s.depth += 1
            if s.depth == 8:
                hit = s.token is not None and s.token == record["target_token"]
                s.depth = s.ahead if hit else 0
                saved += s.depth
                accepted += int(hit)
                s.index += 1
                s.ahead, s.token = 0, None
                if s.index == len(s.rows):
                    s.end = now + 1
        groups += len(set(active))
        rows += len(active)
        peak = max(peak, len(active))
        busy += int(bool(active))
        now += 1
    latencies = sorted(s.end - s.arrival for s in states)
    n = sum(s.index for s in states)
    assert rows >= n * 8 and 0 <= saved <= 7 * accepted
    return dict(makespan=now, busy=busy, groups=groups, rows=rows, peak_rows=peak,
                attempts=launches, hits=accepted, reused_quanta=saved,
                mean_response=round(mean(latencies), 3), p95=latencies[ceil(.95 * len(states)) - 1])


def sweep(path):
    meta = json.loads((path / "status.json").read_text())
    assert meta["shared_prefix_tokens"] > 0 and meta["shared_prefix_sha256"]
    traces = list(read(path).values())
    out = {}
    for skew in (0, 1, 3, 8):
        arrivals = [skew * i for i in range(len(traces))]
        runs = {"ar": replay(traces, arrivals, "ar")}
        for k in range(1, 8):
            runs[f"fixed-{4*k}"] = replay(traces, arrivals, "fixed", k)
            for mode in ("group", "wait"):
                for phase in range(k):
                    runs[f"{mode}-{4*k}-{phase}"] = replay(traces, arrivals, mode, k, phase)
        out[str(skew)] = runs
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(sweep(args.path), indent=1))
