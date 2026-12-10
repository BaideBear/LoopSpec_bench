"""Recompute the small operator-mode study from published immutable evidence."""
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import tarfile
import tempfile

from bench.common import ROOT, digest, read_json, write_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import validate_arm
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA
from scripts.probe_huginn_operator_modes import METHODS, MODES
from scripts.report_h800_fixed_main import contents, sealed
from scripts.report_huginn_h800_fixed64 import FROZEN, INPUT_ARCHIVE
from bench.recurrent.matrix import CONFIG

DIRECTORY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-operator-modes"


def frozen_case(batch, slot=0):
    """Rebuild the development selection independently of its saved input packet."""
    config = read_json(CONFIG)
    with tempfile.TemporaryDirectory() as temporary:
        assets = Path(temporary)
        with tarfile.open(INPUT_ARCHIVE) as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            for checksum, path in ((config["canonical"]["sha256"], assets / config["canonical"]["path"]),
                    (config["independent_cohort_sha256"], assets / "cohort.json")):
                item, = [f for f in manifest["files"] if f["sha256"] == checksum]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(item["path"]).read())
        records, cases = paired64.load_cases(config, assets, assets / "cohort.json",
                                             "huginn-3.5b", "independent", batch)
        case = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), config,
                                    "huginn-3.5b", "independent", batch, records, cases)[slot]
    return records, case


def audit(directory=DIRECTORY):
    cells, comparisons = [], []
    for batch in (1, 64):
        packets, sequences = {}, {}
        records, case = frozen_case(batch)
        for mode in MODES:
            path = directory / "group-archives" / f"b{batch}-{mode}-slot-00.json"
            receipt = read_json(path)
            identity = receipt["identity"]
            if (identity["batch"] != batch or identity["run"] !=
                    f"huginn-operator-modes-b{batch}-20261206-v4"
                    or identity["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                    or receipt["readback_verified"] is not True):
                raise ValueError("Unexpected operator study receipt")
            files = contents(path.parent / receipt["archive"], receipt)
            inputs = json.loads(files["inputs.json"])
            header = json.loads(files[f"{mode}/setup.json"])
            if (header["code_commit"] != identity["execution_source"]
                    or inputs["source"] != header["code_commit"]
                    or inputs["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                    or inputs["groups"] != 1 or inputs["source_slot"] != 0
                    or len(inputs["samples"]) != batch
                    or inputs["methods"] != list(METHODS)
                    or inputs["output_tokens_per_request"] != 128
                    or header["options"]["deterministic"] != (mode == "deterministic")
                    or header["options"]["share_prompt_kv"]
                    or header["options"]["native_packloop"]
                    or header["formal64"] or not header["diagnostic_only"]):
                raise ValueError("Operator-mode scope differs")
            if (tuple(inputs["samples"]) != tuple(case)
                    or inputs["input_tokens"] != [list(records[key][0]) for key in case]):
                raise ValueError("Development input differs from the original frozen slot")
            complete = sealed("complete.json.gz",
                              files[f"{mode}/timing/slot-00/complete.json.gz"])
            binding = sealed("binding.json", files[f"{mode}/timing/binding.json"])
            result = sealed("result.json.gz", files[f"{mode}/timing/result.json.gz"])
            row = complete["row"]
            if digest(binding) != digest(header) or complete["binding_sha256"] != digest(header):
                raise ValueError("Measurement binding differs")
            paired64.verify_slot(row, case, records, 128, 0, METHODS[1:],
                                 share_prompt_kv=False, require_witnesses=True)
            summary = paired64.summarize([row], [case], records, 128, METHODS[1:],
                                        share_prompt_kv=False, require_witnesses=True)
            if summary != result["summary"] or result["cases"] != [row]:
                raise ValueError("Published summary does not recompute")
            observations = json.loads(files[f"{mode}/concurrency.json"])
            if {r["arm"] for r in observations} != set(METHODS) or len(observations) != len(METHODS):
                raise ValueError("Missing per-arm GPU process observations")
            sequences[mode] = {}
            for method in METHODS:
                arm = sealed("arm.json.gz", files[f"{mode}/timing/slot-00/{method}.json.gz"])
                validate_arm(arm, case, records, 128, 0, False)
                if arm["timing"] != row["arms"][method]:
                    raise ValueError("Saved arm timing differs from completed row")
                sequences[mode][method] = arm["sequences"]
            packets[mode] = dict(inputs=inputs, header=header, row=row)
            ar = row["arms"]["ar"]
            ar_rate = ar["output_tokens"] / ar["batch_seconds"]
            cells.append(dict(batch=batch, mode=mode, gpu_uuid=header["gpu_uuid"],
                source=header["code_commit"], archive_sha256=receipt["sha256"],
                tensor_archive=receipt["tensor_archive"], result_status=result["status"],
                external_gpu_contention=any(r["external_gpu_pids_before"]
                    or r["external_gpu_pids_after"] for r in observations),
                methods={method: dict(tokens_per_second=timing["output_tokens"] / timing["batch_seconds"],
                    speedup=(timing["output_tokens"] / timing["batch_seconds"]) / ar_rate,
                    loop_rows=timing["loop_rows"], loop_steps=timing["loop_steps"],
                    recurrent_forwards=timing["recurrent_forwards"],
                    coda=timing.get("physical_readout"),
                    drifting_requests=0 if method == "ar" else sum(x is not None for x in
                        row["first_shared_ar_difference"][method]),
                    matches_own_ar=method == "ar" or all(x is None for x in
                        row["first_shared_ar_difference"][method]))
                    for method, timing in row["arms"].items()}))
            if mode == "native":
                witness = json.loads(files["native/witness-comparison.json"])
        left, right = (packets[mode] for mode in MODES)
        if left["inputs"] != right["inputs"] or left["header"]["cell"] != right["header"]["cell"]:
            raise ValueError("Operator modes changed the inputs or policy")
        if (left["header"]["gpu_uuid"] != right["header"]["gpu_uuid"]
                or left["header"]["backend_hash"] != right["header"]["backend_hash"]):
            raise ValueError("Operator modes changed the GPU or model backend")
        if not witness["comparisons"] or not witness["finite_and_comparable"]:
            raise ValueError("Missing or invalid fixed-state witness")
        breakdown = Counter((r["comparison"], r.get("mode"), r["exact"])
                            for r in witness["comparisons"])
        comparisons.append(dict(batch=batch, fixed_state_witness=witness,
            tensor_comparison_counts=[dict(comparison=k[0], mode=k[1], exact=k[2], count=n)
                                      for k, n in sorted(breakdown.items(), key=str)],
            cross_mode_output_drift_requests={m: sum(a != b for a, b in zip(
                sequences["deterministic"][m], sequences["native"][m], strict=True)) for m in METHODS},
            native_over_deterministic={m: cells[-1]["methods"][m]["tokens_per_second"] /
                cells[-2]["methods"][m]["tokens_per_second"] for m in METHODS}))
    return dict(kind="huginn-operator-modes-development-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), formal64=False,
        samples_per_batch_tier=1, cells=cells, comparisons=comparisons, goal_complete=False)


def render(report):
    rows = []
    for c in report["cells"]:
        for method, v in c["methods"].items():
            rows.append(f"<tr><td>{c['batch']}</td><td>{c['mode']}</td><td>{method}</td>"
                f"<td>{v['tokens_per_second']:.3f}</td><td>{v['speedup']:.3f}×</td>"
                f"<td>{v['loop_rows']}</td><td>{v['loop_steps']}</td>"
                f"<td>{'匹配' if v['matches_own_ar'] else '漂移'}</td></tr>")
    return """<!doctype html><meta charset="utf-8"><title>Huginn 算子模式开发筛选</title>
<style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:0 20px}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd3dc;padding:7px}
th{background:#eef3f8}.note{background:#fff4d6;padding:15px}</style>
<h1>Huginn 算子模式开发筛选</h1><p class="note">B1、B64 各一个冻结开发 slot，
每模式、每方法计时一次；这不是正式64批结果。各模式各自使用同卡 SGLang AR。
finite/comparable 不等于数值等价；core 见证不证明完整生成普遍等价。
forest_full 含 shared-coda，贡献继续独立解释。</p>
<p>时间：""" + escape(report["observed_at"]) + """</p>
<img src="operator-mode-change.png" alt="普通算子相对确定性算子的单组吞吐变化" style="max-width:100%">
<table><tr><th>B</th><th>模式</th><th>方法</th><th>输出 token/s</th><th>同模式 AR 倍率</th>
<th>loop rows</th><th>loop steps</th><th>同模式输出</th></tr>""" + "".join(rows) + """
</table><p><a href="audit.json">原始核验和张量差异</a> · <a href="README.md">协议及结论边界</a>
· <a href="../20261206-h800-fixed-main/report.html">正式主矩阵</a></p>"""


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(METHODS))
    for offset, c, color in ((-.19, report["comparisons"][0], "#2874a6"),
                              (.19, report["comparisons"][1], "#dc7633")):
        changes = [(c["native_over_deterministic"][m] - 1) * 100 for m in METHODS]
        bars = ax.bar(x + offset, changes, .36, label=f"B={c['batch']}", color=color)
        ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in changes], padding=3, fontsize=8)
    ax.axhline(0, color="#555", lw=1)
    ax.set_xticks(x, ["AR", "WaveFront", "LoopSpec", "LoopSpec-dual", "CopyLoop",
                     "forest_full\n(shared coda)"])
    ax.set_ylabel("Throughput change: native / deterministic - 1 (%)")
    ax.set_title("Huginn ordinary DECODE operator modes — development only", pad=26)
    ax.text(.5, 1.01, "One frozen batch per tier; one timing per arm; 128 output tokens/request",
            transform=ax.transAxes, ha="center", fontsize=9)
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.set_ylim(-6, 12)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(DIRECTORY / f"operator-mode-change.{suffix}", dpi=160)
    plt.close(fig)


def main():
    report = audit()
    write_json(DIRECTORY / "audit.json", report)
    plot(report)
    (DIRECTORY / "report.html").write_text(render(report))
    print(json.dumps({k: v for k, v in report.items() if k not in ("cells", "comparisons")}))


if __name__ == "__main__":
    main()
