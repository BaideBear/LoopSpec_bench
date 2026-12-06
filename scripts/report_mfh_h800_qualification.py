"""Reconcile every immutable native-MFH attempt; never turn setup into throughput."""
from datetime import datetime, timezone
from html import escape
import json

from bench.common import ROOT, decode_json_bytes, digest, read_json, write_json
from scripts.probe_mfh_h800_qualification import control
from scripts.report_h800_fixed_main import contents
from scripts.report_huginn_operator_modes import frozen_case
from scripts.plan_forest_mixed64 import ORIGINAL_FROZEN_SHA

DIRECTORY = ROOT/"docs/research/global_speculation_forest/experiments/20261206-huginn-mfh-native-h800"


def audit():
    records, case = frozen_case(1)
    reference = control(records, case)
    attempts = []
    for label, directory in (("v1", DIRECTORY), ("v2", DIRECTORY/"continuation-v2"),
                             ("v3", DIRECTORY/"continuation-v3")):
        receipts = list((directory/"group-archives").glob("b1-native-*.json"))
        if not receipts:
            attempts.append(dict(version=label, status="not_yet_archived", timings=0,
                                 archive_missing=True))
            continue
        if len(receipts) != 1:
            raise ValueError("Native attempt receipt is ambiguous")
        receipt = read_json(receipts[0])
        if (receipt["identity"]["frozen_plan_sha256"] != ORIGINAL_FROZEN_SHA
                or receipt["identity"]["batch"] != 1 or not receipt["readback_verified"]):
            raise ValueError("Native attempt archive lacks frozen-plan verification")
        files = contents(receipts[0].parent/receipt["archive"], receipt)
        inputs = json.loads(files["inputs.json"])
        if (inputs["formal64"] or inputs["groups"] != 1
                or inputs["warmup"] != 4 or inputs["output_tokens"] != 128
                or inputs["timings_per_successful_arm"] != 1
                or not inputs["no_new_ar_execution"] or not inputs["no_cost_calibration"]
                or not inputs["compatibility_variant"] or inputs["shared_batch_port"]):
            raise ValueError("Native qualification scope changed")
        setup = json.loads(files["native/setup.json"]) if "native/setup.json" in files else None
        if setup is not None:
            if (setup["source"] != receipt["identity"]["execution_source"]
                    or setup["gpu_uuid"] != reference["gpu_uuid"]
                    or setup["common_ar"] != reference
                    or setup["original_frozen_sha256"] != ORIGINAL_FROZEN_SHA
                    or setup["selected_samples"] != list(case)
                    or setup["input_tokens"] != list(records[case[0]][0])
                    or setup["native_source"]["revision"] != "d0b01f7386d3b1856845f5ab41798783db2c27cf"
                    or not setup["native_source"]["tracked_source_unmodified"]
                    or len(setup["native_source"]["files_sha256"]) != 212):
                raise ValueError("Native source, input, target or physical GPU changed")
        failure = json.loads(files["native/failure.json"]) if "native/failure.json" in files else None
        result = decode_json_bytes("result.json.gz", files["native/result.json.gz"]) if (
            "native/result.json.gz" in files) else None
        cpu = json.loads(files["native/cpu-preflight.json"]) if (
            "native/cpu-preflight.json" in files) else None
        if cpu is not None and (not cpu["actual_native_pre_request_guards_passed"]
                or cpu["gpu_executions"] != 0 or not cpu["mock_graph_capabilities_not_actual_capture"]):
            raise ValueError("CPU-only profile check scope changed")
        if failure and result or not failure and not result:
            raise ValueError("Native attempt has ambiguous success/failure evidence")
        if result:
            if (result["formal64"] or result["shared_batch_port"]
                    or result["exact_author_configuration"] or result["timed_executions"] != 1
                    or len(result["output_ids"]) != 128
                    or digest(result["output_ids"]) != result["output_sha256"]
                    or not result["bank_matches_common"]
                    or result["matches_common_sglang_ar"] != (
                        result["output_ids"] == reference["output_ids"])
                    or result["output_tokens_per_second"] != 128/result["batch_seconds"]):
                raise ValueError("Native result does not recompute or lacks common-target binding")
            if setup is None or cpu is None or not setup["declared_runner_overrides"]["draft_raven_parallel_tree"]:
                raise ValueError("Native result lacks its declared graph/profile configuration")
            statistics = result["native_statistics"]
            if (statistics["ordinary_causal_enabled"] != 1 or statistics["q1_final_prefix_mode"] != 2
                    or statistics["joint_core_graph_launches"] < 1):
                raise ValueError("Declared native features did not execute on this qualification group")
            difference = next((dict(index=i, native=a, ar=b) for i, (a,b) in enumerate(
                zip(result["output_ids"], reference["output_ids"], strict=True)) if a != b), None)
            record = dict(version=label, status=result["status"], timings=1,
                tokens_per_second=result["output_tokens_per_second"],
                batch_seconds=result["batch_seconds"], first_output_difference=difference,
                output_ids=result["output_ids"], output_sha256=result["output_sha256"],
                bank_sha256=result["bank_sha256"], bank_matches_common=True,
                initializers=result["initializers"], native_statistics=result["native_statistics"],
                peak_allocated_bytes=result["peak_allocated_bytes"],
                external_gpu_pids_before=result["external_gpu_pids_before"],
                external_gpu_pids_after=result["external_gpu_pids_after"],
                kernel_drift_established=False,
                full_output_matches=result["matches_common_sglang_ar"])
        else:
            record = dict(version=label, status=("failed_during_measurement" if
                failure["stage"] == "measure_once" else "failed_before_timing"), timings=0, failure=failure)
        record.update(source=receipt["identity"]["execution_source"],
            archive_sha256=receipt["sha256"], cpu_preflight=cpu,
            setup=None if setup is None else {
                k:v for k,v in setup.items() if k not in ("common_ar", "native_source", "cell", "input_tokens")},
            source_manifest_sha256=None if setup is None else setup["native_source"]["manifest_sha256"])
        attempts.append(record)
    return dict(kind="mfh-native-h800-external-qualification-audit-v1",
        observed_at=datetime.now(timezone.utc).isoformat(), attempts=attempts,
        formal64=False, shared_batch_port=False, exact_author_configuration=False,
        existing_same_card_ar=reference, original_frozen_sha256=ORIGINAL_FROZEN_SHA,
        goal_complete=False)


def render(report):
    rows = []
    for attempt in report["attempts"]:
        if attempt["timings"]:
            details = f"{attempt['tokens_per_second']:.3f} tok/s；完整输出匹配：{attempt['full_output_matches']}"
        else:
            details = attempt.get("failure", {}).get("error", "尚无归档终态")
        rows.append(f"<tr><td>{attempt['version']}</td><td>{escape(attempt['status'])}</td>"
            f"<td>{attempt['timings']}</td><td>{escape(details)}</td></tr>")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>H800 原生 MFH 资格与配置依赖</title>
<style>body{font:16px system-ui;max-width:1200px;margin:35px auto;padding:0 20px}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd3dc;padding:8px}
th{background:#eef3f8}.note{background:#fff4d6;padding:15px}</style>
<h1>Huginn B1：原生 MFH/LoopAhead 外部资格</h1>
<p class="note">原冻结独立负载B1 slot-00，同物理GPU，直接复用已封存SGLang AR；
没有重跑AR。每个完成的native臂仅计时一次，失败原件不覆盖。
这是显式profile兼容变体，不是完全原样作者配置，不是共享batch移植或完整64批，
也不能由单组结果宣布SOTA或论文加速比复现。</p>
<table><tr><th>尝试</th><th>终态</th><th>完成计时数</th><th>实测或原始失败</th></tr>
""" + "".join(rows) + """</table>
<p>兼容设置保留作者computed Q1 reuse、causal-wide与joint core，
显式满足ordinary Q1 top-k、parallel-tree图与per-node DECODE attention的前置条件。
作者源码212文件SHA不变，target初始bank在图捕获前适配为共同配方。
0.82内存比例与共同底座0.94分开记录。64个图shape的setup不等于64个推理批次。</p>
<p>若输出不同，先保留未分类差异；初始化bank一致或CPU guard通过都不单独证明所有
生成差异属于kernel精度。失败没有0×速度，setup成功也不算吞吐结果。</p>
<p><a href="README.md">完整协议及依赖修复</a> · <a href="audit.json">可重建审计</a> ·
<a href="group-archives/">v1原始证据</a> ·
<a href="continuation-v2/group-archives/">v2原始证据</a> ·
<a href="continuation-v3/group-archives/">v3原始证据</a></p></html>"""


def main():
    report = audit()
    write_json(DIRECTORY/"audit.json", report)
    (DIRECTORY/"report.html").write_text(render(report))
    print(json.dumps([dict(version=v["version"], status=v["status"], timings=v["timings"])
                      for v in report["attempts"]]))


if __name__ == "__main__":
    main()
