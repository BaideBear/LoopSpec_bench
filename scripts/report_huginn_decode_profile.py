"""Validate profiled outputs/work against the unprofiled frozen development group."""
from datetime import datetime, timezone
from html import escape
import json

from bench.common import ROOT, digest, write_json
from scripts.report_h800_fixed_main import contents
from scripts.report_huginn_operator_modes import frozen_case
from scripts.report_h800_fixed_main import sealed
from bench.common import read_json

DIRECTORY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-decode-profile"


def audit():
    old = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-operator-modes/group-archives"
    old_receipt = read_json(old / "b64-deterministic-slot-00.json")
    reference = contents(old / old_receipt["archive"], old_receipt)
    binding = sealed("binding.json", reference["deterministic/timing/binding.json"])
    records, case = frozen_case(64)
    profiles = []
    for arm, folder, key in (
            ("ar", DIRECTORY / "group-archives", "ar-qualified"),
            ("wavefront", DIRECTORY / "continuation-v2/group-archives", "wavefront"),
            ("forest_full", DIRECTORY / "continuation-v2/group-archives", "forest_full")):
        receipt = read_json(folder / f"{key}-slot-00.json")
        files = contents(folder / receipt["archive"], receipt)
        inputs = json.loads(files["inputs.json"])
        setup = json.loads(files[f"{key}/setup.json"])
        execution = read_packet(files[f"{key}/execution.json.gz"])
        stats = json.loads(files[f"{key}/profile-summary.json"])
        prior = sealed("arm.json.gz", reference[f"deterministic/timing/slot-00/{arm}.json.gz"])
        if (tuple(inputs["samples"]) != tuple(case)
                or inputs["input_tokens"] != [list(records[k][0]) for k in case]
                or setup["cell"] != binding["cell"] or setup["options"] != binding["options"]
                or setup["gpu_uuid"] != binding["gpu_uuid"]
                or execution["sequences"] != prior["sequences"]
                or execution["output_sha256"] != [digest(s) for s in prior["sequences"]]
                or execution["work"] != {k: prior["timing"][k] for k in execution["work"]}
                or not execution["window"]["complete"]
                or execution["max_forward_requests"] != 64
                or len(execution["window"]["captured"]) != 64
                or execution["window"]["first_decode_core"] != 128
                or stats["profile_is_formal_timing"]):
            raise ValueError("Profile changed the frozen input, output, work or scope")
        correction = json.loads(files[f"{key}/verification-correction.json"]) if arm == "ar" else None
        if not execution["matches_prior_unprofiled_output"] and (
                correction is None or not correction["matches_prior_unprofiled_output"]):
            raise ValueError("Unresolved output qualification failure")
        profiles.append(dict(arm=arm, setup=setup, archive_sha256=receipt["sha256"],
            raw_profile=receipt["raw_profile"], cpu_correction=correction,
            output_matches=True, work_matches=True, work=execution["work"],
            external_gpu_pids_before=execution["external_gpu_pids_before"],
            external_gpu_pids_after=execution["external_gpu_pids_after"],
            captured_core_rows=sum(r["rows"] for r in execution["window"]["captured"]),
            mean_rows_per_captured_core=sum(r["rows"] for r in
                execution["window"]["captured"]) / 64, profile=stats))
    return dict(kind="huginn-b64-decode-profile-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), profiles=profiles,
        same_physical_gpu=True, formal64=False, formal_timing=False, goal_complete=False)


def read_packet(raw):
    from bench.common import decode_json_bytes
    return decode_json_bytes("execution.json.gz", raw)


def render(report):
    rows = []
    for p in report["profiles"]:
        s = p["profile"]
        stage1 = sum(k["total_ms"] for k in s["top_kernels"] if k["name"] == "_fwd_kernel_stage1")
        rows.append(f"<tr><td>{p['arm']}</td><td>{p['mean_rows_per_captured_core']:.1f}</td>"
            f"<td>{s['window_ms']:.3f}</td><td>{s['kernel_union_ms']:.3f}</td>"
            f"<td>{s['cuda_activity_fraction']:.1%}</td><td>{stage1:.3f}</td></tr>")
    return """<!doctype html><meta charset="utf-8"><title>Huginn B64 解码剖面</title>
<style>body{font:16px system-ui;max-width:1150px;margin:35px auto;padding:0 20px}
td,th{border:1px solid #ccd;padding:10px}table{border-collapse:collapse}.note{background:#fff4d6;padding:15px}</style>
<h1>Huginn B64 解码剖面</h1><p class="note">每方法一次 64-core 短窗口，
算法之间的窗口不代表相同提交 token 数，也不包含完整 token 边界。
这些数值只定位开销，不是正式测速、加速比或可消除 CPU 开销的证明。</p>
<p>""" + escape(report["observed_at"]) + """</p><table><tr><th>方法</th><th>平均窗口行数/core</th>
<th>窗口 ms</th><th>kernel union ms</th><th>观察到 CUDA 活动比例</th><th>attention stage1 kernel 合计 ms</th></tr>
""" + "".join(rows) + """</table><p>三组完整 128-token 输出和计算工作量均与之前未剖析运行一致。
AR 的原失败来自 tuple/list 容器比较；原件保留，CPU 校正验收没有重跑模型。</p>
<p><a href="audit.json">详细核验、kernel、CUDA API 和 NVTX</a> · <a href="README.md">协议与边界</a></p>"""


def main():
    report = audit()
    write_json(DIRECTORY / "audit.json", report)
    (DIRECTORY / "report.html").write_text(render(report))
    print(json.dumps(dict(profiles=len(report["profiles"]), outputs_match=True,
                          work_matches=True, formal_timing=False, goal_complete=False)))


if __name__ == "__main__":
    main()
