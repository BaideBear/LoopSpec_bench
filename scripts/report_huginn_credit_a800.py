"""Audit the finite A800 chain screen from its immutable per-arm archives."""
from datetime import datetime, timezone
from html import escape
import json

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent.forest_evaluation import validate_arm
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_huginn_credit_a800 import METHODS, ALL_METHODS
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_operator_modes import frozen_case

DIRECTORY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-sparse-credit-a800"
BIRTH_METHODS = ("huginn_birth_chain_selected",)
SHARED_METHODS = ("huginn_shared_chain", "huginn_shared_progress_chain")
CONTROL_METHODS = tuple(name for name in ALL_METHODS if name not in (*METHODS, *BIRTH_METHODS, *SHARED_METHODS))


def compact_timing(timing):
    # Full per-request data and detailed traces remain in the immutable packet.
    summary = {key:value for key, value in timing.items()
               if value is None or isinstance(value, (str, int, float, bool))}
    for key in ("physical_readout", "sparse_chain"):
        if key in timing:
            summary[key] = timing[key]
    if "progress_credit" in timing:
        summary["progress_credit"] = {
            key:sum(row[key] for row in timing["progress_credit"])
            for key in ("credit_rejected", "credit_replaced", "discarded_invested_loops")}
    if "forest" in timing:
        summary["forest"] = {key:value for key, value in timing["forest"].items()
                            if key in ("config", "draft_depths", "steps", "selected_cells",
                                       "eligible_cells", "planning_seconds")}
    return summary


def audit(directory=DIRECTORY):
    records, case = frozen_case(64)
    observations, failures, sequence_store, references = [], [], {}, {}
    for group, methods in (("screen", METHODS), ("controls", CONTROL_METHODS),
                           ("birth", BIRTH_METHODS), ("shared", SHARED_METHODS)):
        archive_dir = directory / ("group-archives" if group == "screen" else f"{group}/group-archives")
        for path in sorted(archive_dir.glob("*-slot-00.json")):
            receipt = read_json(path)
            identity = receipt["identity"]
            if (identity["batch"] != 64 or identity["slot"] != "slot-00"
                    or identity["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                    or receipt["readback_verified"] is not True
                    or receipt["independent_backup"] is not True):
                raise ValueError("Unverified A800 archive scope")
            files = contents(archive_dir / receipt["archive"], receipt)
            failed = [json.loads(raw) for name, raw in files.items() if name.endswith("/failure.json")]
            if failed:
                failures.append(dict(receipt=str(path.relative_to(directory)), failures=failed))
                continue
            inputs, setup = (json.loads(files[name]) for name in ("inputs.json", "setup.json"))
            binding = sealed("reference-binding.json", files["reference-binding.json"])
            ar = sealed("reference-ar.json.gz", files["reference-ar.json.gz"])
            validate_arm(ar, case, records, 128, 0, False)
            if (inputs["formal64"] or setup["formal64"]
                    or inputs["batch"] != 64 or inputs["source_slot"] != 0
                    or inputs["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                    or inputs["samples"] != list(case)
                    or inputs["input_tokens"] != [list(records[key][0]) for key in case]
                    or inputs["output_tokens"] != 128 or inputs["warmup"] != 4
                    or inputs["timings_per_successful_arm"] != 1 or not inputs["no_new_ar"]
                    or inputs["coda_depths"] != ([4, 16, 24, 32] if group == "birth" else [8, 16, 24, 32])
                    or inputs["source"] != identity["execution_source"]
                    or setup["source"] != identity["execution_source"]
                    or "A800" not in setup["hardware"]
                    or setup["gpu_uuid"] != binding["gpu_uuid"]
                    or digest(binding) != inputs["reference_binding_sha256"]
                    or digest(binding) != setup["reference_binding_sha256"]):
                raise ValueError("Scope/input/reference binding differs")
            method = identity["key"].removeprefix("a800-b64-")
            if method not in methods or (group, method) in sequence_store:
                raise ValueError("Unexpected or duplicate A800 measurement")
            arm = sealed("arm.json.gz", files[f"{method}/arm.json.gz"])
            validate_arm(arm, case, records, 128, 0, False)
            if (arm["key"]["arm"] != method or arm["key"]["binding_sha256"] != digest(setup)
                    or arm["key"]["slot"] != 0):
                raise ValueError("Measurement is not bound to its saved setup")
            validation = json.loads(files[f"{method}/validation.json"])
            differences = [next((dict(index=i, actual=a, ar=b) for i, (a, b) in
                enumerate(zip(seq, ref, strict=True)) if a != b), None)
                for seq, ref in zip(arm["sequences"], ar["sequences"], strict=True)]
            timing = arm["timing"]
            if method.startswith("huginn_"):
                policy = timing["sparse_chain"]
                expected_depths = [4, 16, 24] if group == "birth" else [8, 16, 24]
                guard = method in ("huginn_progress_chain", "huginn_progress_chain_selected",
                                   "huginn_birth_chain_selected", "huginn_shared_progress_chain")
                if (policy["draft_depths"] != expected_depths
                        or policy["shared_coda"] != (group == "shared")
                        or policy["progress_guard"] != guard
                        or policy["tree"] or policy["suffix"]
                        or not policy["full_target_commit_required"]):
                    raise ValueError("Measured chain differs from its explicit attribution factors")
            rate = timing["output_tokens"] / timing["batch_seconds"]
            if (validation["first_differences"] != differences
                    or validation["matched"] != (not any(differences))
                    or validation["timed_executions"] != 1
                    or validation["tokens_per_second"] != rate):
                raise ValueError("Stored validation/throughput does not recompute")
            reference = dict(gpu_uuid=binding["gpu_uuid"], binding_sha256=digest(binding),
                ar_output_digest=digest(ar["sequences"]),
                ar_tokens_per_second=ar["timing"]["output_tokens"]/ar["timing"]["batch_seconds"])
            if references and reference != next(iter(references.values())):
                raise ValueError("Arms do not share their archived AR")
            references[group] = reference
            sequence_store[(group, method)] = arm["sequences"]
            profile = setup.get("method_profiles", {}).get(method)
            observations.append(dict(group=group, method=method, tokens_per_second=rate,
                speedup_to_reused_ar=rate/reference["ar_tokens_per_second"],
                matched=validation["matched"], first_differences=differences,
                external_contention=bool(validation["external_gpu_pids_before"]
                    or validation["external_gpu_pids_after"]),
                timing=compact_timing(timing), profile=profile,
                archive=str((archive_dir/receipt["archive"]).relative_to(directory)),
                archive_sha256=receipt["sha256"], execution_source=identity["execution_source"],
                validation=validation))
    by_name = {row["method"]:row for row in observations}
    comparisons = []
    for candidate, control, label in (
        ("huginn_sparse_chain", "wavefront", "sparse feedback vs same-screen WaveFront"),
        ("huginn_progress_chain", "huginn_sparse_chain", "hard guard policy effect"),
        ("huginn_credit_chain", "huginn_progress_chain", "credit surrogate vs hard guard"),
        ("forest_full_selected", "forest_full", "public selected vocabulary on prototype"),
        ("huginn_progress_chain_selected", "huginn_progress_chain", "public selected vocabulary on guard"),
        ("huginn_progress_chain_selected", "forest_full_selected", "candidate vs equally optimized prototype"),
        ("huginn_progress_chain", "forest_full", "plain guard vs faster plain prototype"),
        ("huginn_birth_chain_selected", "huginn_progress_chain_selected", "early birth with unchanged five-entry cap"),
        ("huginn_birth_chain_selected", "forest_full_selected", "early birth vs equally optimized prototype"),
        ("huginn_birth_chain_selected", "forest_full", "early birth vs faster prototype variant"),
        ("huginn_shared_chain", "huginn_sparse_chain", "explicit shared-coda factor on sparse chain"),
        ("huginn_shared_progress_chain", "huginn_progress_chain", "explicit shared-coda factor on guard"),
        ("huginn_shared_progress_chain", "huginn_shared_chain", "guard effect within shared-coda chain"),
        ("huginn_shared_chain", "forest_full", "tree-free shared-coda chain vs prototype"),
        ("huginn_shared_progress_chain", "forest_full", "tree-free shared-coda guard vs prototype"),
    ):
        if candidate not in by_name or control not in by_name:
            continue
        a, b = by_name[candidate], by_name[control]
        ta, tb = a["timing"], b["timing"]
        comparisons.append(dict(candidate=candidate, control=control, label=label,
            observed_throughput_ratio=a["tokens_per_second"]/b["tokens_per_second"],
            exact_same_output=sequence_store[(a["group"], candidate)] == sequence_store[(b["group"], control)],
            same_loop_rows=ta["loop_rows"] == tb["loop_rows"],
            same_recurrent_forwards=ta["recurrent_forwards"] == tb["recurrent_forwards"],
            candidate_physical=ta["physical_readout"], control_physical=tb["physical_readout"]))
    return dict(kind="a800-sparse-feedback-control-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), formal64=False,
        frozen_plan_sha256=ORIGINAL_FROZEN_SHA, batch=64, slot=0,
        expected_arms=list(ALL_METHODS), archived_arms=len(observations),
        missing_arms=[name for name in ALL_METHODS if name not in by_name],
        all_outputs_match=all(row["matched"] for row in observations),
        complete=len(observations) == len(ALL_METHODS) and not failures,
        references=references, arms=observations, comparisons=comparisons, failures=failures,
        caveats=["one frozen development slot; no formal64 or SOTA claim",
                 "AR reused on the same physical device, not retimed",
                 "screen and controls run in separate processes at different times",
                 "four coda banks [8,16,24,32]; old reference had [4,8,16,32]",
                 "early-birth followup replaces the D8 coda bank with D4; still four banks",
                 "forest_full includes shared coda; attribute it separately",
                 "selected vocabulary is a common execution optimization, not candidate novelty",
                 "credit uses uncalibrated draft odds and a local cost surrogate"],
        goal_complete=False)


def main():
    report = audit()
    write_json(DIRECTORY/"audit.json", report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = report["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    names = [row["method"] for row in rows]
    axes[0].barh(names, [row["tokens_per_second"] for row in rows])
    axes[0].set_xlabel("Output tokens / second (inclusive)")
    axes[1].barh(names, [row["timing"]["loop_rows_per_decoded_token"] for row in rows])
    axes[1].set_xlabel("Actual loop rows / decoded token")
    axes[0].invert_yaxis()
    fig.suptitle("Huginn A800 B64, original frozen slot-00; one timing per arm")
    fig.tight_layout()
    fig.savefig(DIRECTORY/"throughput-work.svg")
    plt.close(fig)
    table = "".join(
        f"<tr><td>{escape(row['method'])}</td><td>{row['tokens_per_second']:.3f}</td>"
        f"<td>{row['speedup_to_reused_ar']:.3f}×</td><td>{row['matched']}</td>"
        f"<td>{row['timing']['loop_rows_per_decoded_token']:.3f}</td>"
        f"<td>{row['timing']['recurrent_forwards']}</td>"
        f"<td>{escape(json.dumps(row['timing']['physical_readout']))}</td></tr>"
        for row in rows)
    pairs = "".join(f"<li>{escape(pair['label'])}: {pair['observed_throughput_ratio']:.4f}×; "
        f"same output={pair['exact_same_output']}, same loop rows={pair['same_loop_rows']}, "
        f"same core forwards={pair['same_recurrent_forwards']}</li>" for pair in report["comparisons"])
    (DIRECTORY/"report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>A800 Huginn：无树反馈与公平强对照</title>
<style>body{{font:16px system-ui;margin:30px auto;max-width:1500px;padding:0 20px}}
table{{border-collapse:collapse;font-size:14px}}td,th{{border:1px solid #ccd;padding:8px}}
img{{width:100%}}code{{overflow-wrap:anywhere}}.note{{background:#fff4d5;padding:16px}}</style>
<h1>A800 Huginn B64：归档 {report['archived_arms']}/{len(ALL_METHODS)} 项</h1>
<p class="note">这是原冻结64次执行计划中B64的slot00开发筛选，不是全部64批。
每请求128输出；warmup4不计入；每项只计时一次。缺失结果不补0，不把容量拒绝称作CUDA OOM。
同卡AR复用完整归档；墙钟包含prefill和decode。单点优势不等于SOTA。</p>
<img src="throughput-work.svg" alt="各候选吞吐和实际计算行数">
<table><tr><th>方法</th><th>token/s</th><th>相对复用AR</th><th>完整输出匹配</th>
<th>loop rows/token</th><th>core forwards</th><th>物理读出计数</th></tr>{table}</table>
<h2>预声明的归因对照</h2><ul>{pairs}</ul>
<p>forest_full带shared-coda，须单独归因；selected vocabulary是给双方的共同执行优化。
信用阈值使用未校准draft odds，当前不能据此宣称最优调度或论文创新已成立。
两个进程运行时间不同，一次计时不提供统计显著性。</p>
<p>未归档项：{escape(', '.join(report['missing_arms']) or '无')}；
失败包：{len(report['failures'])}。每项来源、SHA、首次token差异、上传计数和原始计时见
<a href="audit.json">audit.json</a>；配置及备份协议见<a href="README.md">README</a>。</p></html>""")
    print(json.dumps(dict(archived=report["archived_arms"], missing=report["missing_arms"],
        failures=len(report["failures"]), complete=report["complete"])))


if __name__ == "__main__":
    main()
