"""Recompute high-batch quota coverage and paired rates from sealed evidence."""
from datetime import datetime, timezone
from functools import cache
from html import escape
import json

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.forest_evaluation import validate_arm
from bench.recurrent.matrix import sha256_file
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_credit_a800 import DIRECTORY as SCREEN, compact_timing
from scripts.report_huginn_h800_fixed64 import FROZEN
from scripts.report_huginn_operator_modes import frozen_case

DIRECTORY = ROOT/"docs/research/global_speculation_forest/experiments/20261206-huginn-chain-high-a800"
METHODS = ("forest_full", "huginn_shared_chain")


def audit(directory=DIRECTORY):
    if sha256_file(FROZEN) != ORIGINAL_FROZEN_SHA:
        raise ValueError("Original frozen input plan changed")
    quotas = {int(batch):len(slots) for batch, slots in
              read_json(FROZEN)["models"]["huginn-3.5b"]["independent"].items()}
    if sum(quotas.values()) != 64:
        raise ValueError("This is the original64 total, not a per-batch64 plan")
    entries = [(True, SCREEN/f"controls/group-archives/a800-b64-forest_full-slot-00.json"),
               (True, SCREEN/f"shared/group-archives/a800-b64-huginn_shared_chain-slot-00.json")]
    entries += [(False, path) for path in sorted(directory.rglob("*-slot-*.json"))]
    rows, failures, seen = [], [], {}
    binding_by_batch = {}
    selected_case = cache(frozen_case)
    for carried, path in entries:
        receipt = read_json(path)
        identity = receipt["identity"]
        if (not receipt["readback_verified"] or not receipt["independent_backup"]
                or identity["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA):
            raise ValueError("High-batch packet is not independently backed up")
        files = contents(path.parent/receipt["archive"], receipt)
        raw_failures = [json.loads(raw) for name, raw in files.items() if name.endswith("/failure.json")]
        if raw_failures:
            failures.append(dict(identity=identity, failures=raw_failures, archive_sha256=receipt["sha256"]))
            continue
        inputs, setup = (json.loads(files[name]) for name in ("inputs.json", "setup.json"))
        batch, slot = inputs["batch"], inputs["source_slot"]
        method = identity["key"].removeprefix(f"a800-b{batch}-")
        key = batch, slot, method
        if (batch not in (16, 32, 64) or not 0 <= slot < quotas[batch] or method not in METHODS
                or identity["batch"] != batch or identity["slot"] != f"slot-{slot:02d}"):
            raise ValueError("Unknown slot or method")
        if key in seen:
            if seen[key] != receipt["sha256"]:
                raise ValueError("Duplicate timing for a frozen method/slot")
            continue
        seen[key] = receipt["sha256"]
        records, case = selected_case(batch, slot)
        binding = sealed("reference-binding.json", files["reference-binding.json"])
        ar = sealed("reference-ar.json.gz", files["reference-ar.json.gz"])
        arm = sealed("arm.json.gz", files[f"{method}/arm.json.gz"])
        for packet in (ar, arm):
            validate_arm(packet, case, records, 128, slot, False)
        if (inputs["samples"] != list(case)
                or inputs["input_tokens"] != [list(records[key][0]) for key in case]
                or inputs["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or inputs["source"] != identity["execution_source"]
                or setup["source"] != identity["execution_source"]
                or inputs["output_tokens"] != 128 or inputs["warmup"] != 4
                or inputs["timings_per_successful_arm"] != 1 or not inputs["no_new_ar"]
                or inputs["coda_depths"] != [8, 16, 24, 32]
                or inputs["reference_binding_sha256"] != digest(binding)
                or setup["reference_binding_sha256"] != digest(binding)
                or setup["gpu_uuid"] != binding["gpu_uuid"] or "A800" not in setup["hardware"]
                or ar["key"]["binding_sha256"] != digest(binding)
                or arm["key"]["binding_sha256"] != digest(setup)
                or arm["key"]["slot"] != slot or arm["key"]["arm"] != method):
            raise ValueError("Frozen input, target reference or measurement binding changed")
        if batch in binding_by_batch and binding_by_batch[batch] != digest(binding):
            raise ValueError("Within-tier target binding changed")
        binding_by_batch[batch] = digest(binding)
        if method == "huginn_shared_chain":
            policy = arm["timing"]["sparse_chain"]
            if (policy["target_depth"] != 32 or policy["draft_depths"] != [8, 16, 24]
                    or policy["progress_guard"] or not policy["shared_coda"]
                    or policy["tree"] or policy["suffix"]
                    or not policy["full_target_commit_required"]):
                raise ValueError("Candidate scope changed")
        else:
            profile = setup["method_profiles"][method]
            if profile["implementation"] != "forest" or not profile["forest"]["share_readout_cache"]:
                raise ValueError("Original full prototype changed")
        validation = json.loads(files[f"{method}/validation.json"])
        differences = [next((dict(index=i, actual=a, ar=b) for i, (a, b) in
            enumerate(zip(seq, ref, strict=True)) if a != b), None)
            for seq, ref in zip(arm["sequences"], ar["sequences"], strict=True)]
        timing = arm["timing"]
        rate = timing["output_tokens"]/timing["batch_seconds"]
        if (validation["first_differences"] != differences
                or validation["matched"] != (not any(differences))
                or validation["timed_executions"] != 1 or validation["tokens_per_second"] != rate):
            raise ValueError("High-batch throughput/validation does not recompute")
        rows.append(dict(batch=batch, slot=slot, method=method, carried=carried,
            matched=not any(differences), first_differences=differences,
            external_contention=bool(validation["external_gpu_pids_before"] or validation["external_gpu_pids_after"]),
            timing=compact_timing(timing), tokens_per_second=rate,
            gpu_uuid=setup["gpu_uuid"], source=identity["execution_source"],
            output_digest=digest(arm["sequences"]), ar_output_digest=digest(ar["sequences"]),
            archive_sha256=receipt["sha256"], archive=str((path.parent/receipt["archive"]).relative_to(ROOT))))
    summaries = []
    for batch in (16, 32, 64):
        local = [row for row in rows if row["batch"] == batch]
        paired = sorted(set.intersection(*[{row["slot"] for row in local if row["method"] == method}
                                          for method in METHODS]))
        summary = dict(batch=batch, quota=quotas[batch], paired_slots=paired,
            paired_groups=len(paired), complete=len(paired) == quotas[batch],
            rates={}, total_output_tokens={}, total_seconds={},
            total_work={},
            all_outputs_match=all(row["matched"] for row in local) if local else None,
            external_contention=any(row["external_contention"] for row in local))
        for slot in paired:
            a, b = ([row for row in local if row["slot"] == slot and row["method"] == method][0]
                    for method in METHODS)
            if a["output_digest"] != b["output_digest"] or a["ar_output_digest"] != b["ar_output_digest"]:
                raise ValueError("Paired outputs differ; do not silently rank them as equivalent")
        for method in METHODS:
            selected = [row for row in local if row["slot"] in paired and row["method"] == method]
            if selected:
                tokens = sum(row["timing"]["output_tokens"] for row in selected)
                seconds = sum(row["timing"]["batch_seconds"] for row in selected)
                summary["rates"][method] = tokens/seconds
                summary["total_output_tokens"][method] = tokens
                summary["total_seconds"][method] = seconds
                summary["total_work"][method] = {
                    key:sum(row["timing"][key] for row in selected)
                    for key in ("loop_steps", "loop_rows", "decoded_tokens", "recurrent_forwards")}
        if summary["rates"]:
            summary["candidate_over_prototype"] = summary["rates"][METHODS[1]]/summary["rates"][METHODS[0]]
        summaries.append(summary)
    for failure in failures:
        identity = failure["identity"]
        batch, slot = identity["batch"], int(identity["slot"].removeprefix("slot-"))
        failure["later_completed_pair"] = all((batch, slot, method) in seen for method in METHODS)
    return dict(kind="a800-huginn-tree-free-high-quota-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        original_all_batch_quotas=quotas, high_batch_groups=24,
        expected_high_batch_arms=48, archived_high_batch_arms=len(rows),
        new_archived_arms=sum(not row["carried"] for row in rows),
        carried_arms=sum(row["carried"] for row in rows),
        all_high_batch_measurements_complete=all(s["complete"] for s in summaries)
            and all(f["later_completed_pair"] for f in failures),
        all_outputs_match=all(row["matched"] for row in rows),
        summaries=summaries, arms=rows, failures=failures, all64_complete=False, goal_complete=False,
        caveats=["A800 evidence does not replace H800 measurements",
                 "B64 slot00 carried across processes/time; all new slots paired within one process",
                 "shared coda changes draft trajectories and is separately attributed",
                 "once per group; no statistical significance or external SOTA claim",
                 "only high-batch subset of the unchanged original64 allocation",
                 "AR reused on same physical device; no new AR or calibration"])


def main():
    report = audit()
    write_json(DIRECTORY/"audit.json", report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    valid = [row for row in report["summaries"] if row["rates"]]
    for method in METHODS:
        axes[0].plot([row["batch"] for row in valid], [row["rates"][method] for row in valid],
                     marker="o", label=method)
    axes[1].plot([row["batch"] for row in valid],
                 [row["candidate_over_prototype"] for row in valid], marker="o")
    axes[1].axhline(1, color="gray", linestyle="--")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64], [16, 32, 64])
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Inclusive output tokens / second")
    axes[1].set_ylabel("Candidate / prototype throughput")
    axes[0].legend(fontsize=9)
    for row in valid:
        axes[1].annotate(f"{row['paired_groups']}/{row['quota']} groups",
                         (row["batch"], row["candidate_over_prototype"]), xytext=(0, 10),
                         textcoords="offset points", ha="center", fontsize=8)
    fig.suptitle("A800 Huginn: original frozen high-batch quotas (partial until indicated)")
    fig.tight_layout()
    fig.savefig(DIRECTORY/"batch-throughput.svg")
    plt.close(fig)
    table = ""
    for row in report["summaries"]:
        values = [f"{row['rates'][name]:.3f}" if name in row["rates"] else "—" for name in METHODS]
        ratio = f"{row['candidate_over_prototype']:.4f}×" if row["rates"] else "—"
        table += f"<tr><td>{row['batch']}</td><td>{row['paired_groups']}/{row['quota']}</td>"
        matched = row["all_outputs_match"] if row["all_outputs_match"] is not None else "未测"
        table += f"<td>{values[0]}</td><td>{values[1]}</td><td>{ratio}</td><td>{matched}</td></tr>"
    (DIRECTORY/"report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>A800 Huginn无树链：原高batch配额</title><style>
body{{font:16px system-ui;max-width:1150px;margin:32px auto;padding:0 20px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccd;padding:9px}}img{{max-width:100%}}
.note{{background:#fff3d4;padding:15px}}</style><h1>高batch原配额：已归档{report['archived_high_batch_arms']}/48臂</h1>
<p class="note">原计划总计64次batch推理；这里只补其中B16/B32/B64的24组。
每个方法每组一次计时，128输出；warmup4排除；AR复用；B64 slot00的两臂原SHA携入。
未满配额的曲线为部分结果，不是每档64组或已完成全档SOTA。</p>
<img src="batch-throughput.svg" alt="吞吐和相对原型的比值随batch变化">
<table><tr><th>B</th><th>配对组/原配额</th><th>原型 token/s</th><th>无树链 token/s</th>
<th>链/原型</th><th>已归档输出匹配</th></tr>{table}</table>
<p>吞吐按总输出token/总时长重算，不平均每组速度。只用共同完成的同组作配对。
已归档新臂{report['new_archived_arms']}、携入{report['carried_arms']}、失败包{len(report['failures'])}。
共享coda改变浅层轨迹，单独归因；无树链没有suffix或LoopFill候选树。
单次接近结果不提供显著性或新颖性证明，A800结果不充作H800结果。</p>
<p><a href="audit.json">逐臂SHA、来源、计算量、差异和失败信号</a> ·
<a href="README.md">预声明及到期边界</a></p></html>""")
    print(json.dumps(dict(arms=report["archived_high_batch_arms"],
        summaries=report["summaries"], complete=report["all_high_batch_measurements_complete"])))


if __name__ == "__main__":
    main()
