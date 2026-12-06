"""Audit a single frozen prefix-load development experiment and its archived control."""
from datetime import datetime, timezone
from html import escape
import argparse
import json
from pathlib import Path

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import validate_arm
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_operator_modes import frozen_case
from scripts.probe_huginn_shared_prefix import METHODS

DIRECTORY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-shared-prefix"
CONTROL = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-pinned-metadata"
WORK = ("decoded_tokens", "output_tokens", "loop_steps", "loop_rows", "recurrent_forwards",
        "mixed_forwards", "max_width", "max_forward_requests", "physical_readout")


def audit(directory=DIRECTORY):
    records, case = frozen_case(64)
    cells, headers, full_sequences, witnesses = [], [], [], None
    for mode, folder, prefix in (("pinned_control", CONTROL, "pinned"), ("shared_prefix", directory, "prefix")):
        p = folder / "group-archives"
        receipt = read_json(p / f"b64-{prefix}-slot-00.json")
        if (receipt["status"] != "complete" or not receipt["readback_verified"]
                or receipt["identity"]["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or receipt["identity"]["batch"] != 64):
            raise ValueError("Experiment lacks a complete verified frozen-group receipt")
        files = contents(p / receipt["archive"], receipt)
        inputs = json.loads(files["inputs.json"])
        setup = json.loads(files[f"{prefix}/setup.json"])
        if (inputs["source"] != setup["code_commit"]
                or inputs["source"] != receipt["identity"]["execution_source"]
                or tuple(inputs["samples"]) != tuple(case)
                or inputs["input_tokens"] != [list(records[k][0]) for k in case]
                or inputs["methods"] != list(METHODS)
                or inputs["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or inputs["output_tokens_per_request"] != 128
                or inputs["warmup"] != 4 or inputs["formal64"]
                or setup["tokens"] != 128 or setup["warmup"] != 4
                or setup["formal64"] or not setup["diagnostic_only"]
                or not setup["options"]["deterministic"]
                or setup["options"]["share_prompt_kv"]
                or setup["options"]["native_packloop"]
                or setup["timed_executions_per_successful_arm"] != 1):
            raise ValueError("Prefix development configuration or input differs")
        if mode == "shared_prefix":
            if not setup["pinned_metadata"] or not setup["shared_prefix_decode"]:
                raise ValueError("Optimized arm did not enable declared execution paths")
            witnesses = json.loads(files[f"{prefix}/kernel-witness.json"])
            if (witnesses["qualified"] is not True
                    or {v["dimension"] for v in witnesses["cases"]} != {64, 80, 128, 256}
                    or any(not v["kv_unchanged"] or not v["finite"] or not v["all_queries_compared"]
                           or v["paired_queries"] < 2 for v in witnesses["cases"])):
                raise ValueError("Incomplete or failed read-only kernel qualification")
        binding = sealed("binding.json", files[f"{prefix}/timing/binding.json"])
        complete = sealed("complete.json.gz", files[f"{prefix}/timing/slot-00/complete.json.gz"])
        result = sealed("result.json.gz", files[f"{prefix}/timing/result.json.gz"])
        if digest(binding) != digest(setup) or complete["binding_sha256"] != digest(setup):
            raise ValueError("Invalid execution binding")
        row = complete["row"]
        paired64.verify_slot(row, case, records, 128, 0, METHODS[1:],
                             share_prompt_kv=False, require_witnesses=True)
        summary = paired64.summarize([row], [case], records, 128, METHODS[1:],
                                    share_prompt_kv=False, require_witnesses=True)
        if result["summary"] != summary or result["cases"] != [row]:
            raise ValueError("Saved prefix summary does not recompute")
        observations = json.loads(files[f"{prefix}/concurrency.json"])
        if len(observations) != 3 or {v["arm"] for v in observations} != set(METHODS):
            raise ValueError("Missing GPU contention observations")
        counters = json.loads(files[f"{prefix}/reuse.json"]) if mode == "shared_prefix" else []
        if mode == "shared_prefix" and (
                len(counters) != 3 or {v["arm"] for v in counters} != set(METHODS)):
            raise ValueError("Missing per-arm prefix reuse counts")
        methods, sequences = {}, {}
        ar_rate = row["arms"]["ar"]["output_tokens"] / row["arms"]["ar"]["batch_seconds"]
        for method in METHODS:
            arm = sealed("arm.json.gz", files[f"{prefix}/timing/slot-00/{method}.json.gz"])
            validate_arm(arm, case, records, 128, 0, False)
            if arm["timing"] != row["arms"][method]:
                raise ValueError("Saved arm differs from complete row")
            attempt = sealed("attempt.json", files[f"{prefix}/timing/slot-00/{method}.attempt-000.json"])
            if attempt["status"] != "complete" or any(
                    v.startswith(f"{prefix}/timing/slot-00/{method}.attempt-")
                    and not v.endswith(".attempt-000.json") for v in files):
                raise ValueError("An arm was timed more than once")
            timing = arm["timing"]
            rate = timing["output_tokens"] / timing["batch_seconds"]
            sequences[method] = arm["sequences"]
            count = next((v for v in counters if v["arm"] == method), None)
            delta = None if count is None else {
                k: count["after"][k] - count["before"][k] for k in
                ("attention_calls", "prepared_pairs", "prepared_common_positions")}
            methods[method] = dict(tokens_per_second=rate, own_ar_speedup=rate / ar_rate,
                output_sha256=digest(arm["sequences"]),
                work={k: timing.get(k) for k in WORK}, reuse=delta,
                uploader=None if count is None else count["uploader"],
                matches_own_ar=sequences[method] == sequences["ar"])
        headers.append(setup)
        full_sequences.append(sequences)
        cells.append(dict(mode=mode, source=setup["code_commit"],
            gpu_uuid=setup["gpu_uuid"], archive_sha256=receipt["sha256"], methods=methods,
            observed_external_gpu_contention=any(v["external_gpu_pids_before"]
                or v["external_gpu_pids_after"] for v in observations)))
    for key in ("cell", "options", "backend_hash", "gpu_uuid", "execution_environment"):
        if headers[0][key] != headers[1][key]:
            raise ValueError(f"Prefix comparison changed {key}")
    comparisons = {}
    for method in METHODS:
        left, right = (c["methods"][method] for c in cells)
        comparisons[method] = dict(prefix_over_pinned=right["tokens_per_second"] / left["tokens_per_second"],
            identical_work=left["work"] == right["work"],
            identical_tokens=full_sequences[0][method] == full_sequences[1][method],
            drifting_requests=sum(a != b for a, b in zip(
                full_sequences[0][method], full_sequences[1][method], strict=True)))
    return dict(kind="huginn-shared-prefix-development-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), formal64=False,
        groups_per_mode=1, timings_per_successful_arm=1,
        batch=64, source_slot=0, frozen_plan_sha256=ORIGINAL_FROZEN_SHA,
        cells=cells, comparisons=comparisons, kernel_qualification=witnesses,
        model_kernel_dispatch_qualified=all(cells[1]["methods"][m]["reuse"]["attention_calls"] > 0
                                            for m in METHODS if m != "ar"),
        goal_complete=False)


def render(report):
    rows = []
    for method, comp in report["comparisons"].items():
        left, right = (c["methods"][method] for c in report["cells"])
        rows.append(f"<tr><td>{escape(method)}</td><td>{left['tokens_per_second']:.3f}</td>"
            f"<td>{right['tokens_per_second']:.3f}</td>"
            f"<td>{(comp['prefix_over_pinned']-1)*100:+.2f}%</td>"
            f"<td>{right['own_ar_speedup']:.4f}×</td>"
            f"<td>{comp['drifting_requests']}</td><td>{comp['identical_work']}</td>"
            f"<td>{right['reuse']['attention_calls']}</td></tr>")
    dispatch = ("真实模型的 WaveFront 和 forest_full 都实际调用了新 kernel。"
                if report["model_kernel_dispatch_qualified"] else
                "接线失败：真实模型新kernel调用数为0。EagerRunner重建batch时丢掉附加字段；"
                "本次数据只保留为接线控制，不能判断前缀复用优化的收益。修正版另存，不覆盖本次。")
    decision = ("有效执行后，WaveFront未获得正收益，forest_full回退；停止将当前成对scalar实现扩展至正式64批。"
                if report["model_kernel_dispatch_qualified"] else
                "本轮不作优化收益判断；修复接线后另存新实验。")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Huginn B64 只读 KV 前缀加载复用</title>
<style>body{font:16px system-ui;max-width:1200px;margin:35px auto;padding:0 20px}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd3dc;padding:8px}
th{background:#eef3f8}.note{background:#fff4d6;padding:15px}</style>
<h1>Huginn B64：只读 KV 前缀加载复用</h1>
<p class="note">单个原冻结开发批次，每臂一次，同卡完整 SGLang AR；
两侧都启用 pinned metadata。直接复用已归档控制，不重复测速。
不是正式64批结果，也没有统计显著性或外部 SOTA 结论。
forest_full 的 shared-coda 贡献继续单列。</p><p class="note">""" + dispatch + """</p>
<p>""" + decision + """</p><img src="shared-prefix-change.png"
alt="当前实现相对已归档pinned控制的单批吞吐变化" style="max-width:100%">
<table><tr><th>方法</th><th>Pinned 控制 tok/s</th><th>Prefix tok/s</th><th>变化</th>
<th>Prefix / 自身AR</th><th>漂移请求</th><th>工作相同</th><th>复用attention调用</th>
</tr>""" + "".join(rows) + """</table>
<p>合成资格检查覆盖非整tile公共前缀、分歧尾部、多个split与单例，逐行与原生
attention和独立FP64 dense oracle比较，确认KV没有被写入。
这不能单独证明每个真实生成漂移都是kernel数值问题；输出与工作差异在表中独立报告。
prepared pairs/common positions是计划计数，不是实际HBM流量测量。</p>
<p>AR本轮没有可复用查询，使用原生attention；它的单次吞吐波动不能归因为新kernel收益。
完整生成tokens和工作计数是否相同单独核对，不用kernel精度解释真实状态或路径变化。
本组未出现CUDA OOM或容量失败。</p>
<p>机制只在物理KV路径逐位置相同的完整tile上共同加载K/V；
独立保留QK、softmax、PV和各自尾部，不修改候选/深度/循环状态/coda规则。
没有可复用对时回退原生DECODE。单批出现性能回退即停止扩大此原型。</p>
<p><a href="audit.json">完整审计</a> · <a href="README.md">实验协议</a> ·
<a href="group-archives/">逐组原始证据及独立备份回执</a></p></html>"""


def plot(report, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(report["comparisons"])
    changes = [(report["comparisons"][m]["prefix_over_pinned"]-1)*100 for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(["AR\n(native fallback)", "WaveFront", "forest_full\n(shared coda)"],
                  changes, color=["#5485bd", "#6e9d77", "#d09942"])
    ax.bar_label(bars, labels=[f"{v:+.2f}%" for v in changes], padding=4)
    ax.axhline(0, color="#555", lw=1)
    ax.set_ylabel("Throughput change vs archived pinned control (%)")
    title = ("Prefix kernel active" if report["model_kernel_dispatch_qualified"]
             else "INTEGRATION FAILURE: prefix kernel inactive")
    ax.set_title(f"Huginn B64 single development batch — {title}", fontsize=11)
    ax.set_ylim(min(-2, min(changes)-2), max(2, max(changes)+1.5))
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(directory / "shared-prefix-change.png", dpi=160)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=DIRECTORY)
    args = cli.parse_args()
    report = audit(args.directory)
    write_json(args.directory / "audit.json", report)
    plot(report, args.directory)
    (args.directory / "report.html").write_text(render(report))
    print(json.dumps(report["comparisons"]))


if __name__ == "__main__":
    main()
