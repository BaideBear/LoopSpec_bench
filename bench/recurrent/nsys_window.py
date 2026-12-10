"""Untimed decode-window instrumentation and conservative Nsight summaries."""
from collections import defaultdict
from contextlib import closing, contextmanager
from functools import wraps
import sqlite3


def interval_union(intervals, start, end):
    """Clip and merge intervals; concurrent kernels must not be double counted."""
    clipped = sorted((max(start, a), min(end, b)) for a, b in intervals
                     if b > start and a < end and b > a)
    merged = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged), merged


@contextmanager
def trace_decode_window(executor, first=128, count=64):
    """Count physical ordinary DECODE calls, including quiet-window cores."""
    import torch
    from .forest import ForestController, ForestTree
    from .policies import GreedyPipeline

    bridge, replacements = executor.bridge, []
    state = dict(first_decode_core=first, requested_decode_cores=count,
                 observed_decode_cores=0, captured=[], complete=False)
    active, ordinal, handle = False, 0, None
    original = bridge._core

    def core(batch, hidden, injected):
        nonlocal active, ordinal, handle
        decode = batch.forward_mode == bridge.mode
        if decode and ordinal == first:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            handle = torch.cuda.nvtx.range_start("capture_window")
            active = True
        if active:
            if not decode:
                raise ValueError("Decode window unexpectedly contains EXTEND core")
            state["captured"].append(dict(ordinal=ordinal, rows=hidden.shape[0]))
            with torch.cuda.nvtx.range("recurrent_model"):
                result = original(batch, hidden, injected)
        else:
            result = original(batch, hidden, injected)
        if decode:
            ordinal += 1
        if active and len(state["captured"]) == count:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_end(handle)
            torch.cuda.profiler.stop()
            active, handle = False, None
            state["complete"] = True
        return result

    def wrap(obj, name, label):
        previous = getattr(obj, name)
        @wraps(previous)
        def traced(*args, **kwargs):
            if active:
                with torch.cuda.nvtx.range(label):
                    return previous(*args, **kwargs)
            return previous(*args, **kwargs)
        replacements.append((obj, name, previous))
        setattr(obj, name, traced)

    try:
        if first < 0 or count < 1:
            raise ValueError("Need a nonempty decode window")
        bridge._core = core
        for obj, name, label in (
                (executor, "_decode_routes", "routes"),
                (executor, "_readout_selected", "readout_select"),
                (bridge, "_stage", "decode_metadata"),
                (bridge, "coda", "coda_model"),
                (bridge, "prelude", "prelude_model"),
                (bridge.runner.attn_backend, "init_forward_metadata", "attention_metadata"),
                (ForestController, "prepare", "forest_prepare"),
                (ForestController, "plan", "forest_plan"),
                (ForestTree, "step", "forest_step"),
                (GreedyPipeline, "plan", "policy_plan"),
                (GreedyPipeline, "step", "policy_step")):
            wrap(obj, name, label)
        yield state
    finally:
        if active:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_end(handle)
            torch.cuda.profiler.stop()
        bridge._core = original
        for obj, name, previous in reversed(replacements):
            setattr(obj, name, previous)
        state["observed_decode_cores"] = ordinal


def summarize_sqlite(path):
    """Attribute kernels by launch correlation; CPU ranges are inclusive."""
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"StringIds", "NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL"}
        if not required <= tables:
            raise ValueError("Missing GPU kernels or NVTX; this is not a valid CUDA profile")
        strings = dict(connection.execute("SELECT id,value FROM StringIds"))
        nvtx = [dict(r) for r in connection.execute("SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL")]
        for r in nvtx:
            r["label"] = r.get("text") or strings.get(r.get("textId"), "")
        roots = [r for r in nvtx if r["label"] == "capture_window"]
        if len(roots) != 1 or roots[0]["end"] <= roots[0]["start"]:
            raise ValueError("Need one complete capture_window range")
        start, end = roots[0]["start"], roots[0]["end"]
        ranges = [r for r in nvtx if r["label"] != "capture_window"
                  and r["start"] >= start and r["end"] <= end]
        kernels = [dict(r) for r in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL")
                   if r["end"] > start and r["start"] < end]
        if not kernels:
            raise ValueError("Capture window contains no GPU kernels")
        api_by_correlation, api_stats = defaultdict(list), defaultdict(lambda: [0, 0])
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if table not in tables:
                continue
            for record in connection.execute("SELECT * FROM " + table):
                r = dict(record)
                if r["end"] < start or r["start"] > end:
                    continue
                label = strings.get(r["nameId"], str(r["nameId"]))
                api_stats[label][0] += 1
                api_stats[label][1] += max(0, min(end, r["end"]) - max(start, r["start"]))
                scope = [n for n in ranges if n["globalTid"] == r["globalTid"]
                         and n["start"] <= r["start"] and n["end"] >= r["end"]]
                r["scope"] = min(scope, key=lambda n: n["end"] - n["start"])["label"] if scope else "unattributed"
                api_by_correlation[r["correlationId"]].append(r)
        kernel_stats, role_stats = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for r in kernels:
            duration = min(end, r["end"]) - max(start, r["start"])
            name = strings.get(r["demangledName"], str(r["demangledName"]))
            kernel_stats[name][0] += 1
            kernel_stats[name][1] += duration
            scopes = {a["scope"] for a in api_by_correlation.get(r["correlationId"], [])}
            scope = scopes.pop() if len(scopes) == 1 else "unattributed"
            role_stats[scope][0] += 1
            role_stats[scope][1] += duration
        activity = [(r["start"], r["end"]) for r in kernels]
        kernel_ns, _ = interval_union(activity, start, end)
        copies = []
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table in tables:
                copies.extend(dict(r) for r in connection.execute("SELECT * FROM " + table)
                              if r["end"] > start and r["start"] < end)
        activity.extend((r["start"], r["end"]) for r in copies)
        busy_ns, _ = interval_union(activity, start, end)
        ranges_stats = defaultdict(lambda: [0, 0])
        for r in ranges:
            ranges_stats[r["label"]][0] += 1
            ranges_stats[r["label"]][1] += r["end"] - r["start"]
        def entries(stats):
            return [dict(name=k, count=v[0], total_ms=v[1] / 1e6)
                    for k, v in sorted(stats.items(), key=lambda kv: -kv[1][1])]
        return dict(window_ms=(end - start) / 1e6, kernel_count=len(kernels),
            kernel_union_ms=kernel_ns / 1e6, cuda_activity_union_ms=busy_ns / 1e6,
            no_observed_cuda_activity_ms=((end - start) - busy_ns) / 1e6,
            cuda_activity_fraction=busy_ns / (end - start),
            top_kernels=entries(kernel_stats)[:60], kernel_launch_scopes=entries(role_stats),
            cuda_api_inclusive=entries(api_stats), nvtx_cpu_inclusive=entries(ranges_stats),
            copies_or_memsets=len(copies), profile_is_formal_timing=False,
            limitations=[
                "Capture starts inside a DECODE core and ends after the last captured core; not an entire token boundary.",
                "Profiler perturbation is included. Gaps are not a direct measurement of removable CPU overhead.",
                "Inclusive CPU ranges and sums of overlapping GPU kernels are not additive wall-clock partitions.",
                "Kernel duration alone does not establish memory bandwidth, compute utilization or a causal optimization gain."])
