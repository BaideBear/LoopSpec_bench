"""Validate archived coda-only evidence and render separate factor curves."""
import argparse
import base64
from collections import Counter
import csv
import gzip
from hashlib import sha256
import html
import io
import json
from math import isfinite
from pathlib import Path
import tarfile

from bench.common import ROOT, digest, read_json
from bench.recurrent.cell_checkpoint import _payload_digest
from bench.recurrent.paired64 import arm_order, request_id
from scripts.publish_forest_groups import validate_archive
from scripts.run_huginn_coda_controls import BATCHES, ORDER, QUOTAS
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA

STUDY = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-coda-only-fixed64"
REMOTE = "/root/gs/huginn-coda-only-fixed64/"


def unseal_bytes(raw, name):
    value = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
    expected = value.pop("payload_sha256")
    if _payload_digest(value) != expected:
        raise ValueError("Invalid sealed member: " + name)
    return value


def verify_speed_group(receipt, members, launch, preflight):
    identity = receipt["identity"]
    batch = identity["batch"]
    slot = int(identity["slot"].removeprefix("slot-"))
    if (identity["run"] != "huginn-coda-only-fixed64" or identity["key"] != f"coda-b{batch}"
            or identity["execution_source"] != launch["code_commit"]
            or identity["frozen_plan_sha256"] != launch["frozen_plan_sha256"]
            or batch not in BATCHES or not 0 <= slot < QUOTAS[BATCHES.index(batch)]):
        raise ValueError("Archive identity differs from original coda-only plan")
    base = f"repo/results/coda-b{batch}/"
    binding = unseal_bytes(members[base + "binding.json"], "binding.json")
    if (binding["kind"] != "huginn-coda-only-original-fixed64-v1"
            or binding["code_commit"] != launch["code_commit"]
            or binding["gpu_uuid"] != launch["gpu_uuid"]
            or binding["profiles"] != preflight["profiles"]
            or binding["arena"] != preflight["arena"]
            or binding["samples"] != preflight["samples"]
            or binding["input_sha256"] != preflight["input_sha256"]
            or binding["frozen_plan_sha256"] != launch["frozen_plan_sha256"]
            or (binding["target_depth"], binding["draft"], binding["tokens"]) != (32, 8, 128)):
        raise ValueError("Coda group changed source, inputs, target, profiles, arena or GPU")
    complete = unseal_bytes(members[base + identity["slot"] + "/complete.json.gz"], "complete.json.gz")
    if complete["binding_sha256"] != digest(binding):
        raise ValueError("Completion belongs to a different arena/configuration binding")
    row = complete["row"]
    case = preflight["samples"][slot]
    hashes = preflight["input_sha256"][slot]
    if (row["slot"] != slot or row["samples"] != case
            or row["order"] != arm_order(slot, ORDER[1:])
            or set(row["arms"]) != set(ORDER)):
        raise ValueError("Completion changed original slot/order/arms")
    outputs, timings = {}, {}
    ids = [request_id(slot, key, i) for i, key in enumerate(case)]
    for arm in ORDER:
        saved = unseal_bytes(members[base + identity["slot"] + "/" + arm + ".json.gz"], arm + ".json.gz")
        expected = dict(binding_sha256=digest(binding), slot=slot, arm=arm,
                        request_ids=ids, input_sha256=hashes, tokens=128)
        timing, sequences = saved["timing"], saved["sequences"]
        if saved["key"] != expected or timing != row["arms"][arm] or len(sequences) != batch:
            raise ValueError("Raw timed arm differs from the original input or complete row")
        if (len(timing["requests"]) != batch or timing["output_tokens"] != 128 * batch
                or timing["decoded_tokens"] != 127 * batch
                or timing["max_forward_requests"] != batch
                or timing["recurrent_forwards"] < 1
                or (batch > 1 and timing["mixed_forwards"] < 1)
                or not all(type(timing[k]) in (int, float) and isfinite(timing[k]) and timing[k] > 0
                           for k in ("batch_seconds", "decode_seconds"))
                or timing["decode_seconds"] > timing["batch_seconds"]):
            raise ValueError("Arm did not execute the full batch with a valid single timing")
        placement = timing["allocator_placement"]
        if (placement["slots"] != binding["arena"]["logical_slots"]
                or placement["no_live_requests"] is not True):
            raise ValueError("Common allocator placement proof differs")
        for i, (request, tokens) in enumerate(zip(timing["requests"], sequences, strict=True)):
            if (len(tokens) != 128 or any(type(t) is not int or t < 0 for t in tokens)
                    or request["request_id"] != ids[i] or request["input_sha256"] != hashes[i]
                    or request["output_tokens"] != 128 or request["output_sha256"] != digest(tokens)):
                raise ValueError("Raw output witness or request identity differs")
        outputs[arm], timings[arm] = sequences, timing
    differences = {arm: [next((i for i, (a, b) in enumerate(zip(out, ref, strict=True)) if a != b), None)
                         for out, ref in zip(outputs[arm], outputs["ar"], strict=True)]
                   for arm in ORDER[1:]}
    if row["first_shared_ar_difference"] != differences:
        raise ValueError("Reported common-AR output agreement differs from raw tokens")
    metrics = []
    for arm in ORDER:
        timing = timings[arm]
        config = binding["profiles"][arm].get("config")
        prefill_heads = (1 if arm == "ar" or config["share_readout_cache"]
                         else 1 + len(config["readout_depths"]))
        metrics.append(dict(batch=batch, slot=slot, arm=arm, output_tokens=timing["output_tokens"],
            seconds=timing["batch_seconds"], decode_seconds=timing["decode_seconds"],
            non_decode_residual_seconds=timing["batch_seconds"] - timing["decode_seconds"],
            loop_steps=timing["loop_steps"], loop_rows=timing["loop_rows"],
            recurrent_forwards=timing["recurrent_forwards"],
            decode_coda_rows=timing["physical_readout"]["coda_rows"],
            decode_vocabulary_rows=timing["physical_readout"]["vocabulary_rows"],
            inferred_prefill_coda_rows=sum(r["input_tokens"] for r in timing["requests"])
                * prefill_heads,
            peak_allocated_bytes=timing["peak_allocated_bytes"]))
    return dict(batch=batch, slot=slot, matched=all(x is None for d in differences.values() for x in d),
                first_shared_ar_difference=differences, archive_sha256=receipt["sha256"],
                metrics=metrics)


def load_evidence(directory, study=STUDY):
    files = {item["path"]: item for item in read_json(study / "deployment-files.json")}
    for name in ("launch.json", *(f"input-preflight/b{batch}.json" for batch in BATCHES)):
        raw = (study / name).read_bytes()
        if sha256(raw).hexdigest() != files[name]["sha256"] or len(raw) != files[name]["bytes"]:
            raise ValueError("Input qualification or launch changed after deployment: " + name)
    launch = read_json(study / "launch.json")
    if launch["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA:
        raise ValueError("Do not substitute a different original64 plan")
    preflights = {batch: read_json(study / f"input-preflight/b{batch}.json") for batch in BATCHES}
    groups, failures, diagnostics = {}, [], []
    for path in sorted(directory.glob("*.json")):
        receipt = read_json(path)
        if "identity" not in receipt:
            continue
        if receipt["readback_verified"] is not True or Path(receipt["archive"]).name != receipt["archive"]:
            raise ValueError("Require verified compact archives with safe names")
        raw = (directory / receipt["archive"]).read_bytes()
        validate_archive(raw, receipt)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
            members = {m.name: archive.extractfile(m).read() for m in archive.getmembers()}
        archived_launch = json.loads(members["launch.json"])
        if archived_launch != launch:
            raise ValueError("Archive belongs to a different launch")
        identity = receipt["identity"]
        if identity["key"].startswith("coda-b"):
            result = verify_speed_group(receipt, members, launch, preflights[identity["batch"]])
            key = result["batch"], result["slot"]
            if key in groups:
                raise ValueError("Duplicate batch/slot would overweight the factor")
            groups[key] = result
        elif identity["key"] == "target-audit":
            prefix = "repo/results/target-audit/slot-00/"
            result = unseal_bytes(members[prefix + "result.json.gz"], "result.json.gz") if prefix + "result.json.gz" in members else None
            arms = {arm: unseal_bytes(members[prefix + arm + ".json.gz"], arm + ".json.gz")
                    for arm in ORDER if prefix + arm + ".json.gz" in members}
            if result is not None:
                if set(arms) != set(ORDER):
                    raise ValueError("Diagnostic summary is missing its raw arm receipts")
                matches = all(arms[arm]["outputs"] == arms["ar"]["outputs"] for arm in ORDER[1:])
                if matches != result["output_tokens_match"] or any(
                        digest(arms[arm]["audit"]) != result["audit_sha256"][arm] for arm in ORDER):
                    raise ValueError("Diagnostic summary differs from its witnesses")
            diagnostics.append(dict(identity=identity, result=result, arms=arms))
        elif identity["key"] == "failures":
            failures.append(unseal_bytes(members[
                "repo/results/coda-failures/" + identity["slot"] + "/failure.json.gz"], "failure.json.gz"))
        else:
            raise ValueError("Unknown archive role")
    return launch, [groups[k] for k in sorted(groups)], diagnostics, failures


def aggregate(groups):
    summaries = []
    for batch, quota in zip(BATCHES, QUOTAS, strict=True):
        selected = [g for g in groups if g["batch"] == batch]
        matched = bool(selected) and all(g["matched"] for g in selected)
        totals = {arm: Counter() for arm in ORDER}
        for group in selected:
            for metric in group["metrics"]:
                totals[metric["arm"]].update({k: value for k, value in metric.items()
                                             if k not in ("batch", "slot", "arm", "peak_allocated_bytes")})
                totals[metric["arm"]]["peak_allocated_bytes"] = max(
                    totals[metric["arm"]]["peak_allocated_bytes"], metric["peak_allocated_bytes"])
        rates = ({arm: totals[arm]["output_tokens"] / totals[arm]["seconds"] for arm in ORDER}
                 if matched else {arm: None for arm in ORDER})
        factor = rates["coda_shared"] / rates["coda_separate"] if matched else None
        changed_groups = 0
        for group in selected:
            metrics = {m["arm"]: m for m in group["metrics"]}
            changed_groups += any(metrics["coda_shared"][k] != metrics["coda_separate"][k]
                for k in ("loop_rows", "loop_steps", "decode_coda_rows",
                          "decode_vocabulary_rows", "recurrent_forwards"))
        work_changed = bool(changed_groups) if selected else None
        summaries.append(dict(batch=batch, completed_groups=len(selected), planned_groups=quota,
            complete=len(selected) == quota, output_witnesses_match=matched if selected else None,
            tokens_per_second=rates, shared_over_separate=factor,
            relative_to_common_AR=({arm: rates[arm] / rates["ar"] for arm in ORDER}
                                   if matched else {arm: None for arm in ORDER}),
            shared_changes_decode_work=work_changed, changed_decode_work_groups=changed_groups,
            work={arm: dict(total) for arm, total in totals.items()}))
    return summaries


def render(study, launch, groups, diagnostics, failures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = aggregate(groups)
    data = dict(kind="coda-only-fixed64-factor-report-v1", execution_source=launch["code_commit"],
        verified_speed_groups=len(groups), planned_speed_groups=64,
        panel_complete=len(groups) == 64 and all(g["matched"] for g in groups),
        new_calibration=False, summaries=summaries, diagnostics=diagnostics, failures=failures,
        kernel_attributed=False, universal_equivalence_established=False,
        confidence_intervals_available=False, goal_complete=False)
    (study / "comparison.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    rows = [metric for group in groups for metric in group["metrics"]]
    if rows:
        with (study / "per-group-metrics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for arm, label in zip(ORDER, ("SGLang AR", "Separate coda", "Shared coda"), strict=True):
        points = [s for s in summaries if s["tokens_per_second"][arm] is not None]
        for ax, field in zip(axes[:2], ("tokens_per_second", "relative_to_common_AR"), strict=True):
            ax.plot([s["batch"] for s in points], [s[field][arm] for s in points], marker="o", label=label)
    points = [s for s in summaries if s["shared_over_separate"] is not None]
    axes[2].plot([s["batch"] for s in points], [s["shared_over_separate"] for s in points],
                 marker="D", color="#bd4a24")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.set_xlim(.8, 80)
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.25)
        if not groups:
            ax.text(.5, .5, "GPU results pending", ha="center", transform=ax.transAxes)
            ax.set_yticks([])
    if not groups:
        axes[0].set_ylim(0, 1)
    for ax, label in zip(axes, ("Output tokens/s (inclusive)", "Throughput / same-run AR",
                                "Shared / separate coda throughput"), strict=True):
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    axes[1].axhline(1, color="grey", ls=":")
    axes[2].axhline(1, color="grey", ls=":")
    fig.suptitle(f"Coda-only independent Huginn fixed64: {len(groups)}/64 archived groups")
    fig.savefig(study / "coda-batch-curves.png", dpi=150)
    plt.close(fig)
    encoded = base64.b64encode((study / "coda-batch-curves.png").read_bytes()).decode()
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>Coda独立贡献</title>',
        "<style>body{font:16px/1.7 system-ui;max-width:1260px;margin:30px auto;padding:0 20px}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd6df;padding:7px}"
        "img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>",
        "<h1>Huginn coda共享：独立算法因素</h1>",
        f"<p>已从归档原始token及计时收据核验 {len(groups)}/64 个批执行。"
        "部分组不能代表完整档位；未执行和输出不匹配的点留空。每臂每组一次计时，无误差条。</p>",
        "<p>固定共同arena、逐请求预算、候选生成参数和metadata执行，只切换separate/shared。"
        "同运行SGLang AR作为共同对照，128输出/request，warmup4排除，不新增校准。"
        "共享会改变草稿上下文及工作量，因子收益与纯执行优化分开解读。</p>",
        f'<img alt="Coda独立因素随batch变化" src="data:image/png;base64,{encoded}">',
        "<table><tr><th>Batch</th><th>完成/计划</th><th>Shared/Separate</th><th>解码工作变化组数</th></tr>"]
    for s in summaries:
        ratio = "待执行/无可用速度结论" if s["shared_over_separate"] is None else f'{s["shared_over_separate"]:.4f}×'
        changed = (str(s["changed_decode_work_groups"]) + "/" + str(s["completed_groups"])
                   if s["completed_groups"] else "待测")
        parts.append(f'<tr><td>{s["batch"]}</td><td>{s["completed_groups"]}/{s["planned_groups"]}</td>'
                     f"<td>{ratio}</td><td>{changed}</td></tr>")
    parts.append("</table><p>CSV中的decode_coda_rows/vocabulary_rows来自原执行器的解码计数器。"
        "prefill行数根据每请求输入长度及冻结stored depths计算，标为inferred；"
        "不把它当作单独实测kernel时间。batch−decode仅为非解码残差，"
        "还包含调度/结束开销，不称为精确prefill耗时。</p><h2>同前缀目标状态审计</h2>")
    if not diagnostics:
        parts.append("<p>真实GPU诊断尚无归档收据；CPU oracle不能替代真实状态证据。</p>")
    for packet in diagnostics:
        result = packet["result"]
        parts.append("<pre>" + html.escape(json.dumps(result, indent=2, ensure_ascii=False)) + "</pre>")
        parts.append("<p>该诊断使用普通bridge路径，不能据此证明metadata/CUDA Graph的完整状态等价。"
                     "数值差异保留未分类，不自动归为kernel误差。</p>")
    if failures:
        parts.append("<h2>原始失败证据</h2><pre>" + html.escape(json.dumps(failures, indent=2, ensure_ascii=False)) + "</pre>")
    parts.append('<p><a href="README.md">实验合同</a> · <a href="comparison.json">完整汇总与审计</a>'
                 + (' · <a href="per-group-metrics.csv">已执行组CSV</a>' if rows else "") + '</p></html>')
    (study / "report.html").write_text("\n".join(parts) + "\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=STUDY / "group-archives")
    args = parser.parse_args()
    launch, groups, diagnostics, failures = load_evidence(args.archives)
    result = render(STUDY, launch, groups, diagnostics, failures)
    print(json.dumps({k: result[k] for k in ("verified_speed_groups", "panel_complete", "execution_source")}))


if __name__ == "__main__":
    main()
