"""Rebuild the optional metadata-copy development comparison from sealed evidence."""
from datetime import datetime, timezone
from html import escape
import json

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import validate_arm
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_huginn_pinned_metadata import METHODS, MODES
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_operator_modes import frozen_case
from scripts.report_huginn_decode_profile import read_packet

DIRECTORY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-pinned-metadata"
WORK = ("output_tokens", "decoded_tokens", "loop_rows", "loop_steps",
        "recurrent_forwards", "mixed_forwards", "max_width", "max_forward_requests",
        "physical_readout")


def audit(directory=DIRECTORY):
    records, case = frozen_case(64)
    cells, sequences, headers, inputs_by_mode, work = [], {}, {}, {}, {}
    for mode in MODES:
        path = directory / "group-archives" / f"b64-{mode}-slot-00.json"
        receipt = read_json(path)
        identity = receipt["identity"]
        if (identity["run"] != "huginn-pinned-metadata-b64-20261206-v1"
                or identity["key"] != f"b64-{mode}" or identity["batch"] != 64
                or identity["slot"] != "slot-00"
                or identity["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or receipt["status"] != "complete"
                or receipt["readback_verified"] is not True):
            raise ValueError("Unexpected pinned-metadata receipt")
        files = contents(path.parent / receipt["archive"], receipt)
        inputs = json.loads(files["inputs.json"])
        header = json.loads(files[f"{mode}/setup.json"])
        if (inputs["source"] != identity["execution_source"]
                or header["code_commit"] != identity["execution_source"]
                or inputs["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or tuple(inputs["samples"]) != tuple(case)
                or inputs["input_tokens"] != [list(records[k][0]) for k in case]
                or inputs["methods"] != list(METHODS) or inputs["modes"] != list(MODES)
                or inputs["groups_per_mode"] != 1 or inputs["batch"] != 64
                or inputs["output_tokens_per_request"] != 128 or inputs["warmup"] != 4
                or inputs["timings_per_successful_arm"] != 1
                or not inputs["no_new_calibration"] or inputs["formal64"]
                or header["mode"] != mode or header["tokens"] != 128
                or header["warmup"] != 4 or header["formal64"]
                or not header["diagnostic_only"]
                or header["fixed64_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or header["timed_executions_per_successful_arm"] != 1
                or not header["options"]["deterministic"]
                or header["options"]["share_prompt_kv"]
                or header["options"]["native_packloop"]):
            raise ValueError("Metadata experiment scope differs from the declared protocol")
        binding = sealed("binding.json", files[f"{mode}/timing/binding.json"])
        complete = sealed("complete.json.gz", files[f"{mode}/timing/slot-00/complete.json.gz"])
        result = sealed("result.json.gz", files[f"{mode}/timing/result.json.gz"])
        row = complete["row"]
        if digest(binding) != digest(header) or complete["binding_sha256"] != digest(header):
            raise ValueError("Measurement configuration binding differs")
        paired64.verify_slot(row, case, records, 128, 0, METHODS[1:],
                             share_prompt_kv=False, require_witnesses=True)
        summary = paired64.summarize([row], [case], records, 128, METHODS[1:],
                                    share_prompt_kv=False, require_witnesses=True)
        if result["summary"] != summary or result["cases"] != [row]:
            raise ValueError("Saved summary does not recompute")
        observations = json.loads(files[f"{mode}/concurrency.json"])
        uploads = json.loads(files[f"{mode}/uploads.json"])
        for entries in (observations, uploads):
            if len(entries) != len(METHODS) or {v["arm"] for v in entries} != set(METHODS):
                raise ValueError("Incomplete per-arm observations")
        sequences[mode], work[mode], methods = {}, {}, {}
        ar = row["arms"]["ar"]
        ar_rate = ar["output_tokens"] / ar["batch_seconds"]
        previous_after = None
        for method in METHODS:
            arm = sealed("arm.json.gz", files[f"{mode}/timing/slot-00/{method}.json.gz"])
            validate_arm(arm, case, records, 128, 0, False)
            timing = arm["timing"]
            if timing != row["arms"][method]:
                raise ValueError("Arm packet differs from completed timing row")
            attempt = sealed("attempt.json", files[f"{mode}/timing/slot-00/{method}.attempt-000.json"])
            if attempt["status"] != "complete" or any(
                    name.startswith(f"{mode}/timing/slot-00/{method}.attempt-")
                    and not name.endswith(".attempt-000.json") for name in files):
                raise ValueError("Development protocol requires exactly one successful attempt")
            sequences[mode][method] = arm["sequences"]
            work[mode][method] = {k: timing.get(k) for k in WORK}
            transfer = next(v for v in uploads if v["arm"] == method)
            before, after = transfer["before"], transfer["after"]
            if mode == "blocking":
                if before is not None or after is not None:
                    raise ValueError("Blocking mode unexpectedly used an uploader")
                counters = None
            else:
                if (before is None or after is None
                        or after["pending"] != 0 or after["outstanding_bytes"] != 0
                        or after["completed_sources"] != after["uploads"]
                        or after["uploads"] <= before["uploads"] or after["bytes"] <= before["bytes"]
                        or previous_after is not None and before != previous_after):
                    raise ValueError("Uploader lifetime/counter evidence differs")
                counters = dict(uploads=after["uploads"] - before["uploads"],
                    bytes=after["bytes"] - before["bytes"], before=before, after=after,
                    peak_includes_prior_arms_and_warmup=True)
                previous_after = after
            rate = timing["output_tokens"] / timing["batch_seconds"]
            methods[method] = dict(tokens_per_second=rate, speedup=rate / ar_rate,
                decode_tokens_per_second=timing["decoded_tokens"] / timing["decode_seconds"],
                work=work[mode][method], uploads=counters,
                matches_own_ar=arm["sequences"] == sequences[mode]["ar"])
        headers[mode], inputs_by_mode[mode] = header, inputs
        cells.append(dict(mode=mode, gpu_uuid=header["gpu_uuid"],
            source=header["code_commit"], archive_sha256=receipt["sha256"],
            methods=methods, external_gpu_observations=observations,
            observed_external_gpu_contention=any(v["external_gpu_pids_before"]
                or v["external_gpu_pids_after"] for v in observations)))
    for key in ("cell", "options", "gpu_uuid", "backend_hash", "execution_environment"):
        if headers["blocking"][key] != headers["pinned"][key]:
            raise ValueError(f"Paired modes changed {key}")
    if inputs_by_mode["blocking"] != inputs_by_mode["pinned"]:
        raise ValueError("Paired modes changed inputs")
    if sequences["blocking"] != sequences["pinned"] or work["blocking"] != work["pinned"]:
        raise ValueError("Integer metadata copies changed output or algorithmic work")
    return dict(kind="huginn-pinned-metadata-development-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), formal64=False,
        batch=64, frozen_plan_sha256=ORIGINAL_FROZEN_SHA, source_slot=0,
        groups_per_mode=1, timings_per_successful_arm=1, cells=cells,
        cross_mode_tokens_identical=True, cross_mode_work_identical=True,
        pinned_over_blocking={m: cells[1]["methods"][m]["tokens_per_second"] /
            cells[0]["methods"][m]["tokens_per_second"] for m in METHODS},
        diagnostic_profile=profile_audit(directory),
        default_enabled=False, goal_complete=False)


def profile_audit(directory):
    """Compare matched diagnostic windows without treating them as timings."""
    previous = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-decode-profile/continuation-v2"
    captures = []
    for label, folder in (("blocking", previous), ("pinned", directory / "diagnostic-profile")):
        p = folder / "group-archives"
        receipt = read_json(p / "forest_full-slot-00.json")
        if receipt["status"] != "complete" or receipt["readback_verified"] is not True:
            raise ValueError("Unqualified diagnostic receipt")
        files = contents(p / receipt["archive"], receipt)
        execution = read_packet(files["forest_full/execution.json.gz"])
        setup = json.loads(files["forest_full/setup.json"])
        stats = json.loads(files["forest_full/profile-summary.json"])
        if (not execution["matches_prior_unprofiled_output"]
                or not execution["work_matches_prior"]
                or stats["profile_is_formal_timing"]
                or not execution["window"]["complete"]
                or execution["window"]["first_decode_core"] != 128
                or len(execution["window"]["captured"]) != 64
                or setup.get("pinned_metadata", False) != (label == "pinned")):
            raise ValueError("Diagnostic output, work or window differs")
        captures.append(dict(mode=label, setup=setup, execution=execution, statistics=stats,
                             archive_sha256=receipt["sha256"], raw_profile=receipt["raw_profile"]))
    left, right = captures
    for field in ("gpu_uuid", "cell", "options", "backend_hash", "samples", "reference_binding_sha256"):
        if left["setup"][field] != right["setup"][field]:
            raise ValueError(f"Diagnostic profile changed {field}")
    for field in ("sequences", "work", "window", "output_sha256"):
        if left["execution"][field] != right["execution"][field]:
            raise ValueError(f"Diagnostic profile changed {field}")
    for capture in captures:
        setup, execution = capture["setup"], capture["execution"]
        capture["setup"] = dict(source=setup["source"], gpu_uuid=setup["gpu_uuid"],
            cell_sha256=digest(setup["cell"]), options=setup["options"],
            backend_hash=setup["backend_hash"], input_selection_sha256=digest(setup["samples"]))
        capture["execution"] = dict(output_sha256=digest(execution["sequences"]),
            work=execution["work"], window=execution["window"],
            output_matches_prior=True, work_matches_prior=True,
            external_gpu_pids_before=execution["external_gpu_pids_before"],
            external_gpu_pids_after=execution["external_gpu_pids_after"])
    return dict(formal_timing=False, matched_windows=True, captures=captures,
        interpretation="One capture per mode; includes profiler perturbation. Inclusive CUDA/NVTX times overlap and GPU gaps are not removable CPU time.")


def render(report):
    rows = []
    for method in METHODS:
        left, right = [c["methods"][method] for c in report["cells"]]
        rows.append(f"<tr><td>{escape(method)}</td>"
            f"<td>{left['tokens_per_second']:.3f}</td><td>{right['tokens_per_second']:.3f}</td>"
            f"<td>{(report['pinned_over_blocking'][method]-1)*100:+.2f}%</td>"
            f"<td>{left['speedup']:.4f}×</td><td>{right['speedup']:.4f}×</td>"
            f"<td>{right['work']['loop_rows']}</td></tr>")
    profile_rows = []
    for capture in report["diagnostic_profile"]["captures"]:
        stats = capture["statistics"]
        metadata, = [v for v in stats["nvtx_cpu_inclusive"] if v["name"] == "decode_metadata"]
        sync, = [v for v in stats["cuda_api_inclusive"] if v["name"] == "cudaStreamSynchronize_v3020"]
        profile_rows.append(f"<tr><td>{capture['mode']}</td><td>{stats['window_ms']:.3f}</td>"
            f"<td>{stats['kernel_union_ms']:.3f}</td><td>{metadata['total_ms']:.3f}</td>"
            f"<td>{sync['count']}</td><td>{sync['total_ms']:.3f}</td></tr>")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Huginn B64 pinned metadata 开发对照</title>
<style>body{font:16px system-ui;max-width:1100px;margin:35px auto;padding:0 20px}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd3dc;padding:8px}
th{background:#eef3f8}.note{background:#fff4d6;padding:15px}</style>
<h1>Huginn B64：可选元数据上传优化</h1>
<p class="note">原冻结计划的独立负载 slot-00，每模式一个批次、每方法计时一次；
输出128 token/request，warmup4 不计时。同一张 H800，各模式使用自己的完整 SGLang AR。
这是开发筛选，不是正式64批结果，没有重复测量或统计显著性结论。
forest_full 仍含 shared-coda，其语义贡献单列。</p>
<img src="pinned-metadata-change.png" alt="B64 单开发批吞吐变化" style="max-width:100%">
<table><tr><th>方法</th><th>Blocking tok/s</th><th>Pinned tok/s</th><th>变化</th>
<th>Blocking / AR</th><th>Pinned / AR</th><th>计算行数</th></tr>""" + "".join(rows) + """
</table><p>两模式所有 token、循环步数、计算行数、forward 数与读出计数一致。
每个 measured arm 结束后，pending 与 outstanding bytes 都为0。
两端 GPU 进程快照未见外部进程；该观测不等于连续隔离证明。</p>
<p>优化仅改变两个 DECODE 元数据 tensor 的上传方式，同 stream、CPU 源持有至 CUDA event 完成。
默认保持原路径；WaveFront 的小幅回退和单组样本不足以支持统一默认启用。
不改变候选、目标深度、KV可见范围、coda或浮点算术，不能作为独立论文创新。</p>
<table><tr><th>诊断窗口</th><th>窗口 ms</th><th>Kernel union ms</th>
<th>Metadata inclusive ms</th><th>Stream sync 次数</th><th>Stream sync inclusive ms</th>
</tr>""" + "".join(profile_rows) + """</table>
<p>两次诊断捕获的64个core及逐core行数、完整输出、工作计数均匹配。
Kernel union 基本不变，metadata inclusive 与同步调用减少，支持减少主机等待的解释。
这些时间受 profiler 扰动，inclusive区间相互重叠；窗口缩短不是额外测速结果，
也不能把所有GPU空隙都解释为可移除CPU开销。</p>
<p>原始证据、输入、配置、上传计数与独立备份回执见
<a href="group-archives/">group-archives</a>；
<a href="audit.json">完整审计</a>。
优化后单次诊断捕获见 <a href="diagnostic-profile/">diagnostic-profile</a>，
不能把不同工作窗口时长直接当作加速比。</p></html>"""


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    changes = [(report["pinned_over_blocking"][m] - 1) * 100 for m in METHODS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(["SGLang AR", "WaveFront", "forest_full\n(shared coda)"],
                  changes, color=["#5485bd", "#6e9d77", "#d09942"])
    ax.bar_label(bars, labels=[f"{v:+.2f}%" for v in changes], padding=4)
    ax.axhline(0, color="#555", lw=1)
    ax.set_ylabel("Throughput change: pinned / blocking - 1 (%)")
    ax.set_title("Huginn B64 — one frozen development batch")
    ax.set_ylim(-1.8, 5)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(DIRECTORY / f"pinned-metadata-change.{suffix}", dpi=160)
    plt.close(fig)


def main():
    report = audit()
    write_json(DIRECTORY / "audit.json", report)
    plot(report)
    (DIRECTORY / "report.html").write_text(render(report))
    print(json.dumps(dict(pinned_over_blocking=report["pinned_over_blocking"],
                          cross_mode_work_identical=report["cross_mode_work_identical"])))


if __name__ == "__main__":
    main()
