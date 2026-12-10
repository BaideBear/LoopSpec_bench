"""Matched-state diagnostics only; no model calls and no throughput prediction."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

from bench.recurrent.forest_opportunity import dependency_bundle, key
from bench.recurrent.forest_stage_budget import protected_choices
from bench.common import ROOT

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261205-huginn-state-opportunity"


def frames(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "advance":
                yield event


def choose_local(rows, runnable, guard):
    chosen, protected = protected_choices(rows, runnable)
    if guard == "none":
        return chosen
    states = {key(row["key"]): row for row in rows}
    root, = [row for row in rows if row["root"]]
    roots = {key(root["key"])}
    for candidate in runnable:
        row = states[candidate]
        if row["position"] != root["position"] + 1:
            continue
        if guard == "stage8" and root["completed"] - row["completed"] > 8:
            continue
        required = dependency_bundle(candidate, states, runnable)
        if required is not None:
            protected.update(required)
    chosen = set(protected)
    budget = max(3, len(chosen))
    for candidate in sorted(runnable - chosen,
                            key=lambda k: (-states[k]["score"], states[k]["position"], k)):
        required = dependency_bundle(candidate, states, runnable)
        if required is not None and len(chosen | required) <= budget:
            chosen.update(required)
    assert roots <= chosen <= runnable
    return chosen


def gap_bucket(gap):
    return "<0" if gap < 0 else "0" if gap == 0 else "1..8" if gap <= 8 else (
        "9..16" if gap <= 16 else ">16")


def analyze(path, checksum):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == checksum
    committed = {key(item["key"]) for event in frames(path) for item in event["commits"]}
    counts = {name: Counter() for name in ("none", "stage8", "position_all")}
    omitted = Counter()
    for event in frames(path):
        states = {key(row["key"]): row for row in event["before"]}
        runnable = {key(lane["key"]) for lane in event["lanes"]}
        by_request = defaultdict(list)
        by_lanes = defaultdict(set)
        for row in event["before"]:
            by_request[row["key"][0]].append(row)
        for candidate in runnable:
            by_lanes[candidate[0]].add(candidate)
        selected = {name: set() for name in counts}
        for request, lanes in by_lanes.items():
            for name in counts:
                selected[name].update(choose_local(by_request[request], lanes, name))
        for name, chosen in selected.items():
            c = counts[name]
            c["observed_steps"] += 1
            c["actual_full_rows"] += len(runnable)
            c["hypothetical_selected_rows"] += len(chosen)
            c["original_committed_rows"] += len(runnable & committed)
            c["hypothetical_selected_original_committed_rows"] += len(chosen & committed)
            c["hypothetical_omitted_rows"] += len(runnable - chosen)
            c["hypothetical_omitted_original_committed_rows"] += len((runnable - chosen) & committed)
            c["additional_rows_over_protected"] += len(chosen - selected["none"])
            c["additional_original_committed_rows"] += len((chosen - selected["none"]) & committed)
            c["lost_original_committed_rows_vs_protected"] += len((selected["none"] - chosen) & committed)
        roots = {row["key"][0]: row for row in event["before"] if row["root"]}
        for candidate in runnable - selected["none"]:
            row, root = states[candidate], roots[candidate[0]]
            distance = row["position"] - root["position"]
            assert distance > 0
            label = (str(distance), gap_bucket(root["completed"] - row["completed"]),
                     "eventually_committed" if candidate in committed else "not_committed")
            omitted[label] += 1
    return dict(file=path.name, sha256=checksum, actual_committed_nodes=len(committed),
                choices={name: dict(values) for name, values in counts.items()},
                protected_omission_bins=[dict(position_distance=k[0], root_lead_loops=k[1],
                    hindsight_label=k[2], rows=v) for k, v in sorted(omitted.items())])


def main():
    manifest = json.loads((SOURCE / "raw-trace-manifest.json").read_text())
    results = [analyze(SOURCE / item["file"], item["sha256"])
               for item in manifest["files"] if item["file"].startswith("independent-b64-")]
    payload = dict(scope="Matched original states only; no simulated trajectory, time or causal speedup",
                   future_labels_used_by_selection=False, gpu_executions=0, timed_executions=0,
                   new_calibration=False, actual_gpu_candidate_changed=False,
                   source_manifest_sha256=sha256((SOURCE / "raw-trace-manifest.json").read_bytes()).hexdigest(),
                   analysis_sources={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                       for path in (Path(__file__).resolve(),
                                    ROOT / "bench/recurrent/forest_opportunity.py",
                                    ROOT / "bench/recurrent/forest_stage_budget.py")},
                   draft_depth=8, budget_per_request=3, results=results)
    (HERE / "diagnosis.json").write_text(json.dumps(payload, indent=2) + "\n")
    rows = [dict(trace=result["file"], choice=name, **values)
            for result in results for name, values in result["choices"].items()]
    with (HERE / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# 提交前沿守卫诊断结果",
        "",
        "只分析原完整执行轨迹上的相同状态，不产生新策略实际吞吐或工作结论。",
        "每个选择使用当前信息；hindsight标签只用于下表的最终提交行归因。",
        "",
        "|轨迹|选择|选中行|省下原行|遗漏原提交行|比路径保护多选行|其中原提交行|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"|{row['trace']}|{row['choice']}|{row['hypothetical_selected_rows']}|"
                     f"{row['hypothetical_omitted_rows']}|{row['hypothetical_omitted_original_committed_rows']}|"
                     f"{row['additional_rows_over_protected']}|{row['additional_original_committed_rows']}|")
    for result in results:
        staged = result["choices"]["stage8"]
        useful = staged["additional_original_committed_rows"] / staged["additional_rows_over_protected"]
        lines.extend(["", f"{result['file']}：stage8额外选中的行只有{useful:.2%}属于原最终提交节点；"
                      f"同时挤掉{staged['lost_original_committed_rows_vs_protected']}行原提交计算。"
                      "该守卫缺乏进入GPU试验的依据。"])
    lines.extend(["", "进度守卫相对不使用stage的位置守卫，必须比较多算的代价和遗漏提交行的变化；"
                  "不能单看恢复了多少提交行就宣布调度改善。选择改变后的反馈、候选树、"
                  "epoch和core调用数尚未模拟，原正式64面板维持冻结策略。", ""])
    (HERE / "findings.md").write_text("\n".join(lines))
    print(json.dumps(dict(traces=len(results), gpu_executions=0, choices=rows)))


if __name__ == "__main__":
    main()
