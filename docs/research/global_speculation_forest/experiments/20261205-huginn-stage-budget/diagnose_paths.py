"""Replay original full traces to inspect cap3 omissions; no causal speed estimate."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from bench.common import read_json
from bench.recurrent.forest_opportunity import key, matched_choices
from bench.recurrent.forest_stage_budget import protected_choices
from bench.recurrent.matrix import sha256_file

HERE = Path(__file__).resolve().parent
TRACES = HERE.parent / "20261205-huginn-state-opportunity"


def events(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def main():
    manifest = read_json(TRACES / "raw-trace-manifest.json")
    hashes = {r["file"]: r["sha256"] for r in manifest["files"]}
    rows = []
    for context in ("separate", "shared"):
        path = TRACES / f"independent-b64-{context}.jsonl.gz"
        assert sha256_file(path) == hashes[path.name]
        committed = {key(c["key"]) for e in events(path) if e["kind"] == "advance"
                     for c in e["commits"]}
        counts = Counter()
        for event in events(path):
            if event["kind"] != "advance":
                continue
            before = event["before"]
            runnable = {key(l["key"]) for l in event["lanes"]}
            assert all(l["iterations"] == 1 for l in event["lanes"])
            states = {key(r["key"]): r for r in before}
            active = sum(states[k]["root"] for k in runnable)
            counts["steps"] += 1
            counts["actual_row_steps"] += len(runnable)
            counts["eventual_committed_actual_rows"] += len(runnable & committed)
            if active < 16:
                counts["fallback_steps"] += 1
                continue
            counts["budget_enabled_steps"] += 1
            counts["enabled_actual_rows"] += len(runnable)
            global_cap = matched_choices(before, runnable, 2)
            local_cap = set()
            requests = {k[0] for k in runnable}
            grouped = defaultdict(list)
            for row in before:
                grouped[row["key"][0]].append(row)
            for request in requests:
                local_cap.update(matched_choices(
                    grouped[request], {k for k in runnable if k[0] == request}, 2))
            protected, spine = protected_choices(before, runnable)
            counts["spine_row_steps"] += len(spine)
            counts["spine_exceeds_global_cap_steps"] += len(spine) > 3 * active
            for name, chosen in (("local3", local_cap), ("global3", global_cap),
                                 ("spine_soft3", protected)):
                paused = runnable - chosen
                counts[name + "_paused_row_steps"] += len(paused)
                counts[name + "_paused_eventual_committed_rows"] += len(paused & committed)
                counts[name + "_paused_spine_rows"] += len(paused & spine)
                counts[name + "_changed_steps"] += bool(paused)
        summary = dict(context=context, trace_sha256=hashes[path.name], **counts)
        for name in ("local3", "global3", "spine_soft3"):
            paused = counts[name + "_paused_row_steps"]
            summary[name + "_paused_committed_fraction"] = (
                counts[name + "_paused_eventual_committed_rows"] / paused if paused else 0)
            summary[name + "_paused_actual_fraction"] = paused / counts["enabled_actual_rows"]
        assert counts["eventual_committed_actual_rows"] == 260096
        rows.append(summary)
    result = dict(role="Same-state omission diagnostic; not an alternate execution or speedup",
        trace_source="bc4e11556daaadf9d63288fdab43c83b2b2d6071",
        uses_future_labels_only_for_hindsight=True, new_gpu_measurements=0,
        epoch_replay=False, online_selector_inputs="current score, parent and actual completed stages only",
        limitations="Static one-step choices on full trajectories; actual cap3 holds epochs and changes future states",
        rows=rows)
    (HERE / "path-diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
