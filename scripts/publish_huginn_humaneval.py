"""Audit new requests and extend the primary A800 performance table."""
from collections import Counter
import hashlib
import difflib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, UPSTREAM, digest, git_revision, read_json, write_json
from bench.report import reference_records
from bench.a800_comparison import publish_comparison
from bench.a800_report import REPORT, update_section

BASE = ROOT / "results/huginn_humaneval_20261126"
DESTINATION = ROOT / "docs/benchmarks/huginn_humaneval_20261126"


def main():
    result_rows, profiles, hashes = [], {}, {}
    reference_hashes = {}
    measured_adapters = {}
    for panel, phase, expected_jobs in (("huginn_bank_v2", "main", 8), ("huginn_bank_v2", "batches", 4),
                                        ("ouro_humaneval", "main", 16), ("ouro_humaneval", "batches", 8),
                                        ("ouro_math_batches", "", 8), ("ouro_humaneval_canonical", "main", 8)):
        canonical = panel == "ouro_humaneval_canonical"
        directory = BASE / panel / phase if canonical else BASE / panel / "full" / phase if phase else BASE / panel
        statuses = sorted(directory.glob("*.status.json"))
        assert len(statuses) == expected_jobs, (directory, len(statuses))
        ref_directory = BASE / "ouro_humaneval/full/reference" if canonical else BASE / panel / "full/reference" if phase else ROOT / "results/a800_20261125/full/reference"
        refs = reference_records(ref_directory)
        for ref_path in ref_directory.glob("*.jsonl"):
            reference_hashes[str(ref_path.relative_to(ROOT))] = hashlib.sha256(ref_path.read_bytes()).hexdigest()
        records = []
        source = f"huginn_humaneval_20261126/{panel}/{phase}".rstrip("/")
        for path in statuses:
            status = read_json(path)
            job = status["job"]
            if panel == "ouro_humaneval" and phase == "main" and job["method"] in ("loopspec", "copyloop"):
                continue
            assert status["status"] == "ok", (path, status.get("reason"))
            assert job["measure_latency"] and not job["measure_ar"]
            assert job["max_new_tokens"] == 128 and job["repeats"] == 3 and job["mode"] == "greedy"
            raw = Path(job["output"])
            rows = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
            expected = {(f"{dataset}:{index}", repeat) for dataset in job["datasets"] for index in range(5) for repeat in range(3)}
            assert len(rows) == len(expected)
            assert {(r["sample_id"], r["repeat"]) for r in rows} == expected
            if panel == "huginn_bank_v2":
                assert job["dtype"] == "bfloat16" and job["total_depth"] == 32
                assert job["initial_state"] == "position_bank_fp32_truncated_then_cast"
                for filename in ("bench/worker.py", "bench/huginn_state.py", "bench/huginn_wfd.py"):
                    checksum = status["comparison_adapters"][filename]
                    assert measured_adapters.setdefault(filename, checksum) == checksum
                    snapshot = ROOT / "local/preparation/huginn_measured_sources" / filename
                    actual = snapshot if snapshot.exists() else ROOT / filename
                    assert checksum == hashlib.sha256(actual.read_bytes()).hexdigest()
                if job["method"] in ("loopspec", "copyloop"):
                    assert job["server_max_total_tokens"] == 120000
                    assert status["backend_manifest"]["initial_state"] == job["initial_state"]
            for r in rows:
                assert not r["baseline"]
                assert digest(r["input_ids"]) == r["input_sha256"]
                assert r["model_manifest_sha256"] == status["model_identity"]["manifest_sha256"]
                assert len(r["token_ids"]) == job["batch_size"]
                assert all(len(tokens) == 128 for tokens in r["token_ids"])
                assert r["output_tokens"] == 128 * job["batch_size"]
                assert 0 < r["ttft_seconds"] < r["request_seconds"]
                assert abs(r["tpot_seconds"] - (r["request_seconds"] - r["ttft_seconds"]) / 127) < 1e-10
                key = r["model"], r["sample_id"], r["input_sha256"], r["model_manifest_sha256"]
                assert key in refs
                r["reference_exact_match"] = all(tokens == refs[key] for tokens in r["token_ids"])
                if r["method"] == "wfd":
                    assert r["cuda_graph"] and r["graph_setup_seconds_this_request"] == 0
                    assert r["graph_replays_total"] > 0 and r["n_r_calls"] > 0
                    assert r["n_drafts_proposed"] == r["n_drafts_accepted"] + r["n_drafts_rejected"]
                    assert r["n_rollback_events"] == r["n_drafts_rejected"]
            hashes[str(raw.relative_to(ROOT))] = hashlib.sha256(raw.read_bytes()).hexdigest()
            records.extend(rows)
        summary = read_json(directory / "summary.json")
        assert summary["job_status_counts"] == {"ok": expected_jobs}
        selected_rows = [r for r in summary["results"] if not (panel == "ouro_humaneval" and phase == "main" and r["method"] in ("loopspec", "copyloop"))]
        for row in selected_rows:
            assert row["complete"] and row["reference_checked_requests"] == row["reference_total_requests"] == 15
            assert row["status"] in ("ok", "correctness_failed")
            assert row["ttft_milliseconds"] > 0 and row["tpot_milliseconds"] > 0
            result_rows.append({**row, "source": source})
        profiles[source] = dict(configurations=expected_jobs - (8 if panel == "ouro_humaneval" and phase == "main" else 0), requests=len(records),
            reference_matching_requests=sum(r["reference_exact_match"] for r in records),
            output_tokens=sum(r["output_tokens"] for r in records),
            dataset_status_counts=dict(Counter(r["status"] for r in selected_rows)))
    assert len(result_rows) == 76
    assert sum(profile["requests"] for profile in profiles.values()) == 1140
    audit = dict(all_structural_checks_passed=True, profiles=profiles,
        request_file_sha256=hashes, reference_file_sha256=reference_hashes,
        datasets=read_json(ROOT / "data/loopspec_bench/fixed_samples_with_humaneval.json")["sources"],
        measured_new_requests=1140, measured_new_dataset_results=len(result_rows),
        repeats=3, samples_per_dataset=5, output_tokens_per_sequence=128,
        humaneval_pass_at_1_measured=False, prefill="eager",
        huginn_initialization="one fixed-seed capacity bank per runtime, FP32 truncated normal then BF16; reused by absolute position; setup excluded from request timing",
        failed_initial_run_excluded="results/huginn_humaneval_20261126/huginn (insufficient 8192 KV slots)",
        tokenizer_mismatch_run_excluded="120 original Ouro HumanEval service requests; replaced with canonical-input reruns",
        canonical_inputs_sha256=hashlib.sha256((ROOT / "data/loopspec_bench/fixed_samples_with_humaneval_canonical.json").read_bytes()).hexdigest())
    graph_validation = read_json(BASE / "huginn_graph_validation/summary.json")
    assert graph_validation["graph_control_pairs"] == 6 and not graph_validation["differences"]
    assert graph_validation["graph_reproduces_full_run"]
    graph_validation["request_file_sha256"] = hashlib.sha256((BASE / "huginn_graph_validation/requests.jsonl").read_bytes()).hexdigest()
    graph_validation["validation_script_sha256"] = hashlib.sha256((ROOT / "scripts/validate_huginn_graph.py").read_bytes()).hexdigest()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    write_json(DESTINATION / "summary.json", dict(results=result_rows, audit=audit))
    write_json(DESTINATION / "audit.json", audit)
    provenance = dict(model=read_json(ROOT / "models/Huginn-3.5B/benchmark_manifest.json"),
        configuration=read_json(ROOT / "configs/latency_huginn.json"),
        upstream_commits={name:git_revision(path) for name,path in UPSTREAM.items()},
        measurement_base_commit=git_revision(ROOT),
        other_configurations={name:read_json(ROOT / "configs" / name) for name in
            ("reference_huginn.json", "latency_ouro_humaneval.json", "reference_ouro_humaneval.json", "latency_ouro_batches.json", "latency_ouro_humaneval_servers.json")},
        adapters=measured_adapters,
        current_worker_sha256=hashlib.sha256((ROOT / "bench/worker.py").read_bytes()).hexdigest(),
        measured_worker_reconstruction_patch="measured_worker.patch",
        backends={method:read_json(ROOT / "local/huginn_backends" / method / "benchmark_backend_manifest.json")
                  for method in ("loopspec", "copyloop")})
    write_json(DESTINATION / "provenance.json", provenance)
    measured_worker = ROOT / "local/preparation/huginn_measured_sources/bench/worker.py"
    patch = "".join(difflib.unified_diff((ROOT / "bench/worker.py").read_text().splitlines(True),
        measured_worker.read_text().splitlines(True), fromfile="a/bench/worker.py", tofile="b/bench/worker.py"))
    (DESTINATION / "measured_worker.patch").write_text(patch)
    write_json(DESTINATION / "graph_validation.json", graph_validation)
    published = publish_comparison()
    huginn_rows = [r for r in result_rows if r["model"] == "huginn-3.5b"]
    huginn_counts = dict(Counter(r["status"] for r in huginn_rows))
    humaneval_rows = [r for r in result_rows if r["dataset"] == "humaneval" and r["model"] != "huginn-3.5b"]
    markdown = "\n\n".join([
        "# Huginn / HumanEval 实验与审计",
        "本轮报告采用 1140 条正式投机请求、76 个方法/模型/深度/batch/数据集结果，分 44 个运行任务执行。"
        "另测 Huginn 15 条、Ouro HumanEval 10 条独立 HF 参考请求；Ouro 数学 batch 补测复用已验证的旧参考。"
        "与此前 32 个 batch=1 延迟结果合并后，主表覆盖 108 个受支持结果，展示 54 行组合；每个受支持格子均有同轮实测的三项指标。",
        "Huginn 完整循环 32、分别在第8次或第16次循环后采样草稿、BF16；CopyLoop k=6、shallow 截断、chain flatten、W_CAP=80；"
        "服务 KV 池 120000 槽位、mem_fraction_static=0.85、逻辑上下文 2048、seed=20261125。"
        "官方约 15.65 GB FP32 权重原样保存，运行时转为 BF16。各方法共用固定 seed 的 FP32 截断正态位置状态库，"
        "在初始化/预热期间创建，再转为 BF16；请求内只按绝对 token 位置索引。LoopSpec 的 Huginn 模型层从固定 CopyLoop 后端移植，"
        "调度器仍使用 LoopSpec；所有适配位于 bench/ 和 local/ 副本，未改写上游 submodule。",
        f"Huginn 的 36 个结果组状态为 `{json.dumps(huginn_counts)}`。"
        "结构检查通过不表示完整 token 序列一致；带 † 的组保留测量值、排除严格速度排名。"
        f"Ouro HumanEval 的 {len(humaneval_rows)} 个结果组中，"
        f"{sum(r['eligible_for_ranking'] for r in humaneval_rows)} 个通过全部参考序列检查。"
        "HumanEval 为固定版本的函数补全提示词，各取前 5 题；这轮没有执行生成代码或统计 pass@1。",
        "HumanEval 的两道 Ouro 题目在不同 tokenizer 版本下得到不同的输入 token 切分。"
        "原先 120 条服务请求已保留但排除出主表；LoopSpec/CopyLoop 使用独立 HF 环境生成的固定 token ID 重跑，"
        "本表全部请求均以模型 manifest、样本 ID 和输入 token 哈希匹配参考，覆盖率为 100%。"
        "新增可选 canonical_input_ids 输入路径不影响已完成的 Huginn；记录的测量源码哈希与重建补丁随 provenance 发布。",
        f"针对 Huginn 主实验中与 HF 不一致的样本，每个深度/数据集选 1 题，追加三路径共 18 条完整 128-token 诊断请求。"
        f"CUDA Graph 与相同 adapter eager 的 {graph_validation['graph_control_pairs']} 对输出、真实接受/拒绝/回滚和 R 调用计数完全一致；"
        "graph 输出同时复现主实验。各路径的参考匹配数为 "
        f"`{json.dumps(graph_validation['reference_exact_by_engine'])}`（每路径 6 条选中的分歧样本）。"
        "该对照支持这些样本的分歧并非由 graph replay 单独引入，尚未逐一定位其他数值或适配差异的原因。诊断耗时不进入主性能表。",
        "Huginn WFD 仅捕获真实 R 计算，保留真实接受、拒绝和回滚；prefill、P/C 和调度仍为 eager。"
        "R 使用作者 HuginnGraphAdapter 的 aten Flash varlen 路径，P/C 使用配置中的 torch 后端；"
        "LoopCache 为 flash prefill 与原生 Triton decode，LoopSpec/CopyLoop 为原生 Triton 服务后端。"
        "预热覆盖全部固定样本；正式 WFD 请求新增捕获耗时均为 0。首轮沿用 8192 KV 池导致的失败请求保留在本机 `huginn/` 目录，"
        "正式汇总仅使用扩大 KV 池后的 `huginn_bank_v2/`，不混入失败运行。",
        "[新结果及逐组校验](benchmarks/huginn_humaneval_20261126/summary.json)、"
        "[数据版本/请求与参考哈希审计](benchmarks/huginn_humaneval_20261126/audit.json)、"
        "[模型、配置与适配源码](benchmarks/huginn_humaneval_20261126/provenance.json)、"
        "[图模式控制验证](benchmarks/huginn_humaneval_20261126/graph_validation.json)。"
        "复现入口见 [运行说明](running.md#huginn-humaneval)。原始输出、详细分歧和失败日志留在本机 results/，未纳入 Git。",
    ])
    update_section("expanded", markdown)
    intro = ("当前覆盖 Ouro-1.4B/2.6B 与 Huginn-3.5B，数据集为 GSM8K、MATH-500 和 HumanEval。"
        "Huginn 采用 BF16/32 循环，Ouro 采用 FP16/4 循环；Huginn 各结果组均有严格序列差异（†），暂不参与有效速度排名。"
        "受支持配置的三项指标已全部补齐；“不支持”表示当前实现限制。")
    intro = intro.replace("各结果组均有严格序列差异", f"{huginn_counts.get('correctness_failed', 0)}/{len(huginn_rows)} 个结果组有严格序列差异")
    lines = REPORT.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("当前模型为", "当前覆盖")):
            lines[i] = intro
            break
    REPORT.write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(requests=1140, new_dataset_results=len(result_rows), table_rows=len(published)//4,
                          profiles=profiles), indent=2))


if __name__ == "__main__":
    main()
