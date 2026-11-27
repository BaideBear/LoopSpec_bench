"""Audit speculation events across three models and three fixed datasets."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import ROOT, digest, read_json, write_json
from bench.report import reference_records
from bench.a800_report import update_section, write_legacy_redirect
from scripts.summarize_speculation_audit import reduce_rows, fraction

BASE = ROOT / "results/speculation_huginn_humaneval_20261126"
OLD = ROOT / "results/speculation_audit_20261126"
PERF = ROOT / "results/huginn_humaneval_20261126"
MATH = ROOT / "results/latency_ouro_pilot/main"
SOURCES = {
    "loopspec_x1_only": [(MATH,"loopspec"), (PERF/"huginn_bank_v2/full/main","loopspec"),
                          (PERF/"ouro_humaneval_canonical/main","loopspec")],
    "loopspec_x1_x2": [(OLD/"loopspec_dual_extended/main","loopspec"),
                        (BASE/"huginn_dual/main","loopspec"),(BASE/"ouro_humaneval_dual/main","loopspec")],
    "wfd_cuda_graph": [(MATH,"wfd"),(PERF/"huginn_bank_v2/full/main","wfd"),
                        (PERF/"ouro_humaneval/full/main","wfd")],
    "copyloop": [(OLD/"copyloop/main","copyloop"),(BASE/"huginn_copyloop/main","copyloop"),
                  (BASE/"ouro_humaneval_copyloop/main","copyloop")],
}
MODELS = ("ouro-1.4b", "ouro-2.6b", "huginn-3.5b")
DATASETS = ("gsm8k", "math500", "humaneval")


def record_key(row):
    return row["model"], row["draft_depth"], row["sample_id"], row["repeat"]


def main():
    refs, reference_hashes = {}, {}
    for directory in (ROOT/"results/a800_20261125/full/reference", PERF/"huginn_bank_v2/full/reference",
                       PERF/"ouro_humaneval/full/reference"):
        refs.update(reference_records(directory))
        for path in directory.glob("*.jsonl"):
            reference_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    samples = read_json(ROOT/"data/loopspec_bench/fixed_samples_with_humaneval_canonical.json")["records"]
    canonical = {(s["id"],model):ids for s in samples for model,ids in s["input_ids_by_model"].items()}
    grouped, profiles, hashes, backends = defaultdict(list), {}, {}, {}
    for profile, sources in SOURCES.items():
        records, seen = [], set()
        for directory, method in sources:
            paths = sorted(directory.glob(f"{method}_*.status.json"))
            assert paths, directory
            for path in paths:
                status = read_json(path); job = status["job"]
                assert status["status"] == "ok", (path,status.get("reason"))
                assert job["batch_size"] == 1 and job["repeats"] == 3 and job["max_new_tokens"] == 128
                assert job["mode"] == "greedy"
                depth = 8 if job["model"] == "huginn-3.5b" else 1
                if profile == "loopspec_x1_x2":
                    assert job["draft_depth"] == depth and job["second_draft_depth"] == depth * 2
                if profile == "loopspec_x1_only":
                    assert job.get("second_draft_depth") is None
                raw = Path(job["output"])
                hashes[str(raw.relative_to(ROOT))] = hashlib.sha256(raw.read_bytes()).hexdigest()
                rows = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
                rows = [r for r in rows if not r["baseline"]]
                expected = {(f"{d}:{i}",repeat) for d in job["datasets"] for i in range(5) for repeat in range(3)}
                assert len(rows) == len(expected)
                assert {(r["sample_id"],r["repeat"]) for r in rows} == expected
                for r in rows:
                    key = record_key(r)
                    assert key not in seen, (profile,key)
                    seen.add(key)
                    assert len(r["token_ids"]) == 1 and len(r["token_ids"][0]) == 128
                    assert digest(r["input_ids"]) == r["input_sha256"]
                    assert r["input_ids"] == canonical[r["sample_id"],r["model"]]
                    assert r["model_manifest_sha256"] == status["model_identity"]["manifest_sha256"]
                    reference = refs[r["model"],r["sample_id"],r["input_sha256"],r["model_manifest_sha256"]]
                    r["reference_exact_match"] = r["token_ids"][0] == reference
                    m = r if profile == "wfd_cuda_graph" else r["native_decode_metrics"]
                    if profile == "wfd_cuda_graph":
                        assert r["cuda_graph"]
                        assert m["n_drafts_proposed"] == m["n_drafts_accepted"] + m["n_drafts_rejected"]
                        assert m["n_rollback_events"] == m["n_drafts_rejected"]
                    else:
                        assert m["first_reject"] == m["second_accept"]+m["second_reject"]+m["second_skip"]
                        if profile == "loopspec_x1_x2":
                            assert m["second_verifications"] == m["second_accept"]+m["second_reject"]
                            assert m["audit_q2_full_comparisons"] == m["verified_proposals"]
                            assert m["audit_q2_mismatches_when_x1_failed"] == m["second_reject"]+m["second_skip"]
                            assert 0 <= m["audit_q2_branch_starts"] <= m["audit_q2_proposals"] <= m["audit_q2_readouts"]
                        if profile == "copyloop":
                            hist = {int(k):v for k,v in m["chain_acceptance_histogram"].items()}
                            assert sum(hist.values()) == m["chain_verification_events"]
                            assert sum(k*v for k,v in hist.items()) == m["audit_chain_token_comparisons"]-m["audit_chain_token_mismatches"]
                            assert m["audit_chain_token_mismatches"] == m["audit_chain_mismatched_blocks"] <= m["audit_chain_compared_blocks"]
                            assert m["chain_restarts"]+m["chain_continues"] == m["chain_verification_events"]-1
                            assert m["chain_committed_tokens"] == 127
                    records.append(r)
                    grouped[profile,r["model"],r["draft_depth"],r["dataset"]].append(r)
                if job.get("diagnostic_counters"):
                    label = "loopspec" if method == "loopspec" else "copyloop_"+("ouro14" if job["model"]=="ouro-1.4b" else "ouro26")
                    backend = Path(job.get("counter_backend_root",ROOT/"local/speculation_audit_backends"/label))
                    backend = backend if backend.is_absolute() else ROOT/backend
                    manifest = read_json(backend/"audit_manifest.json")
                    for filename, checksum in manifest["patched_files"].items():
                        assert hashlib.sha256((backend/filename).read_bytes()).hexdigest() == checksum
                    backends[str(backend.relative_to(ROOT))] = manifest
        assert len(records) == (135 if profile == "loopspec_x1_x2" else 270), (profile,len(records))
        profiles[profile] = records
    original_copy = {}
    for directory in (MATH,PERF/"huginn_bank_v2/full/main",PERF/"ouro_humaneval_canonical/main"):
        for path in directory.glob("copyloop_*.jsonl"):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if not r["baseline"]: original_copy[record_key(r)] = r
    for r in profiles["copyloop"]:
        prior = original_copy[record_key(r)]
        assert r["token_ids"] == prior["token_ids"], ("Counter instrumentation changed output",record_key(r))
        for key in ("first_accept","first_reject","chain_acceptance_histogram","chain_verification_events",
                    "chain_committed_tokens","chain_continues","chain_restarts"):
            assert r["native_decode_metrics"][key] == prior["native_decode_metrics"][key], (record_key(r),key)
    rows = [dict(model=model,draft_depth=depth,dataset=dataset,**reduce_rows(profile,records))
            for (profile,model,depth,dataset),records in sorted(grouped.items())]
    assert len(rows) == 63
    model_totals = {model:{profile:reduce_rows(profile,[r for r in records if r["model"]==model])
                          for profile,records in profiles.items()} for model in MODELS}
    audit = dict(all_counter_checks_passed=True,reported_requests=945,new_requests=225,reused_requests=720,
        requests_by_profile={p:len(r) for p,r in profiles.items()},models=list(MODELS),datasets=list(DATASETS),
        batch_size=1,repeats=3,samples_per_dataset=5,max_new_tokens=128,
        copyloop_exact_outputs_and_existing_counters_unchanged=270,
        canonical_input_ids_checked=True,request_file_sha256=hashes,backend_manifests=backends,
        reference_file_sha256=reference_hashes,
        canonical_samples_sha256=hashlib.sha256((ROOT/"data/loopspec_bench/fixed_samples_with_humaneval_canonical.json").read_bytes()).hexdigest(),
        note="Event frequencies, not task accuracy or independent trials. Counter timings do not replace performance measurements.")
    result = dict(rows=rows,model_totals=model_totals,audit=audit)
    BASE.mkdir(parents=True,exist_ok=True)
    write_json(BASE/"summary.json", result)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (BASE/"counters.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n");writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in row.items()})
    destination=ROOT/"docs/benchmarks/speculation_huginn_humaneval_20261126"
    destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/"summary.json",result)
    (destination/"counters.csv").write_bytes((BASE/"counters.csv").read_bytes())
    report = render_report(result)
    (BASE/"report.md").write_text(report)
    update_section("expanded_counters",report)
    write_legacy_redirect("speculation_statistics.md", "expanded_counters")
    print(json.dumps(model_totals,indent=2),flush=True)


def render_report(result):
    rows,totals = result["rows"],result["model_totals"]
    index={(r["profile"],r["model"],r["draft_depth"],r["dataset"]):r for r in rows}
    lines=["# 三模型 / 三数据集投机命中统计","",
        "覆盖 Ouro-1.4B/2.6B 与 Huginn-3.5B，GSM8K/MATH-500/HumanEval 各固定前 5 题；greedy、batch=1、128 输出 token、每题 3 次重复。"
        "Ouro 为 FP16、完整 4 循环，分别在第1次或第2次循环后采样草稿；Huginn 为 BF16、完整 32 循环，分别在第8次或第16次循环后采样草稿、统一位置状态库。"
        "CopyLoop k=6、匹配后缀 1–4 token；WFD 使用真实 CUDA Graph 接受/拒绝路径。","",
        "报告采用 945 条请求：225 条新增诊断、720 条复用；各类为单候选 LoopSpec 270、双候选 LoopSpec 135、WFD 270、CopyLoop 270。"
        "新计数只在本地后端副本增加 CPU 整数操作；CopyLoop 全部 270 条输出及既有计数与对应性能运行逐项一致。"
        "所有输入 token ID 与参考哈希一致。包含与 HF 完整序列有差异的请求，用于解释解码事件；命中率不等于任务准确率，诊断耗时不替换性能表。","",
        "不同方法和单/双候选模式可能生成不同的完整序列；每组命中率来自该路径的实际解码事件，不能视作同一预定 token 轨迹上的受控算法对比。","",
        "## 按模型汇总","",
        "LoopSpec 本表为双候选模式（Ouro：x1 第1次、x2 第2次循环后采样；Huginn：x1 第8次、x2 第16次循环后采样）；WFD/CopyLoop 合并该模型的两个独立草稿深度。各比例按事件计数相除，不平均百分比。","",
        "| 模型 | 双候选 x1 失败 | x1 失败后 x2 命中 | x2 总体预测失败 | x2 条件验证失败 | x2 实际启动 / 二级读出 | WFD 拒绝 | CopyLoop 平均拷贝命中 m | 有拷贝比较时平均 m | 验证后重启 |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |"]
    for model in MODELS:
        t=totals[model];ls=t["loopspec_x1_x2"];w=t["wfd_cuda_graph"];c=t["copyloop"]
        lines.append(f"| {model} | {fraction(ls['x1_failed'],ls['x1_verified'])} | {fraction(ls['x1_miss_x2_hit'],ls['x1_failed'])} | {fraction(ls['x2_prediction_failures_all'],ls['x2_predictions_compared_to_final'])} | {fraction(ls['x2_failed'],ls['x2_verified'])} | {fraction(ls['x2_branch_starts'],ls['x2_readouts'])} | {fraction(w['failed'],w['verified'])} | {c['mean_accepted_copy_length']:.4f} | {c['mean_length_given_copy_comparison']:.4f} | {fraction(c['branch_restarts'],c['continuation_decisions'])} |")
    lines += ["","## LoopSpec 双候选：按数据集","",
        "x2 总体预测失败覆盖所有最终 lane 的二级预测；条件失败只覆盖 x1 失败且存在不同 x2 的验证。"
        "启动统计候选子分支实际进入 pre/GPU 计算的次数，分母为二级读出机会；不把读出、候选产生或最终验证数当作启动数。","",
        "| 模型 | 数据集 | x1、x2 草稿采样时机 | x1 失败 | x1 失败后 x2 命中 | x2 总体预测失败 | x2 条件验证失败 | x2 分支启动 / 二级读出 | x2 验证 / 最终验证 | x1 失败且无可验证 x2 | 参考完全一致请求 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for model in MODELS:
        first=8 if model=="huginn-3.5b" else 1
        for dataset in DATASETS:
            r=index["loopspec_x1_x2",model,first,dataset]
            lines.append(f"| {model} | {dataset} | x1 第{first}次、x2 第{first*2}次循环后采样 | {fraction(r['x1_failed'],r['x1_verified'])} | {fraction(r['x1_miss_x2_hit'],r['x1_failed'])} | {fraction(r['x2_prediction_failures_all'],r['x2_predictions_compared_to_final'])} | {fraction(r['x2_failed'],r['x2_verified'])} | {fraction(r['x2_branch_starts'],r['x2_readouts'])} | {fraction(r['x2_verified'],r['x1_verified'])} | {fraction(r['x1_miss_without_x2'],r['x1_failed'])} | {r['reference_matching_requests']}/{r['requests']} |")
    lines += ["","## 单候选、WFD 与 CopyLoop：按深度 / 数据集","",
        "LoopSpec 此表为性能矩阵中的 x1-only 模式，x2 禁用（x2 失败率分母为 0）。CopyLoop 平均 m 含零；"
        "‘有比较时 m’仅以实际发生拷贝比较的 block 为分母，仍包含比较失败。每个请求 prefill 首 token 不计入解码验证分母。","",
        "| 模型 | 草稿采样时机 | 数据集 | LoopSpec x1 失败 | WFD 验证失败 | CopyLoop 平均 m | 有比较时 m | CopyLoop token 比较失败 | CopyLoop block 比较失败 | 验证后重启 |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | --- | --- | --- |"]
    for model in MODELS:
        for depth in ((8,16) if model=="huginn-3.5b" else (1,2)):
            for dataset in DATASETS:
                ls=index["loopspec_x1_only",model,depth,dataset];w=index["wfd_cuda_graph",model,depth,dataset];c=index["copyloop",model,depth,dataset]
                lines.append(f"| {model} | 第{depth}次循环后采样 | {dataset} | {fraction(ls['x1_failed'],ls['x1_verified'])} | {fraction(w['failed'],w['verified'])} | {c['mean_accepted_copy_length']:.4f} | {c['mean_length_given_copy_comparison']:.4f} | {fraction(c['copy_token_mismatches'],c['copy_token_comparisons'])} | {fraction(c['blocks_with_copy_mismatch'],c['blocks_with_copy_comparisons'])} | {fraction(c['branch_restarts'],c['continuation_decisions'])} |")
    lines += ["","## CopyLoop 命中长度与分母","",
        "| 模型 | m>0 时平均命中 | 没有拷贝比较的验证 | 平均实际提交（含 gold/修正） | 命中长度直方图 m:次数 |",
        "| --- | ---: | --- | ---: | --- |"]
    for model in MODELS:
        c=totals[model]["copyloop"]
        lines.append(f"| {model} | {c['mean_length_given_positive']:.4f} | {fraction(c['blocks_without_copy_comparison'],c['verification_events'])} | {c['mean_committed_tokens_per_verification']:.4f} | {json.dumps(c['acceptance_length_histogram'],sort_keys=True)} |")
    lines += ["","重启率分母为 continues+restarts，排除每个请求最后一次无需续用分支的验证。token/block 比较失败只统计实际提交路径；"
        "m=0 可能是没有拷贝比较，不能直接当作失败。原生 first_reject/final lane 还包含无独立 x1 和未提交的并行结果，不能当作严格候选匹配失败率。"
        "重复请求及同序列事件不是独立样本，这些事件频率不提供总体置信区间。","",
        "[完整计数 CSV](benchmarks/speculation_huginn_humaneval_20261126/counters.csv)、"
        "[逐组统计、分母、参考匹配数及来源哈希](benchmarks/speculation_huginn_humaneval_20261126/summary.json)。"
        "原始补测位于本机 results/speculation_huginn_humaneval_20261126；脚本为 scripts/run_expanded_speculation.sh 与 scripts/summarize_expanded_speculation.py。"
        "下方保留仅 Ouro 数学数据的早期统计，以其原口径解释，不与新增请求重复相加。",""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
