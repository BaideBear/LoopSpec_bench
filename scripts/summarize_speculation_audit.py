"""Audit native proposal counters and publish explicitly defined event rates."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.a800_report import update_section, write_legacy_redirect
from bench.common import digest, read_json, write_json
from bench.report import reference_records

BASE = ROOT / "results/speculation_audit_20261126"
SOURCES = {
    "loopspec_x1_only": (ROOT / "results/latency_ouro_pilot/main", "loopspec"),
    "loopspec_x1_x2": (BASE / "loopspec_dual_extended/main", "loopspec"),
    "wfd_cuda_graph": (ROOT / "results/latency_ouro_pilot/main", "wfd"),
    "copyloop": (BASE / "copyloop/main", "copyloop"),
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def reduce_rows(kind, records):
    c, histogram = Counter(), Counter()
    for row in records:
        metrics = row if kind == "wfd_cuda_graph" else row["native_decode_metrics"]
        c.update({k:v for k,v in metrics.items() if isinstance(v, int) and not isinstance(v, bool)})
        histogram.update({int(k):v for k,v in metrics.get("chain_acceptance_histogram", {}).items()})
    common = {"profile":kind, "requests":len(records),
              "reference_matching_requests":sum(r["reference_exact_match"] for r in records)}
    if kind.startswith("loopspec"):
        total = c["first_accept"] + c["first_reject"]
        second = c["second_accept"] + c["second_reject"]
        starts_observed = all("audit_q1_branch_starts" in r["native_decode_metrics"] for r in records)
        return {**common, "x1_verified":total, "x1_failed":c["first_reject"],
            "x1_failure_rate":ratio(c["first_reject"],total),
            "x1_miss_x2_hit":c["second_accept"], "x2_rescue_given_x1_miss":ratio(c["second_accept"],c["first_reject"]),
            "x2_verified":second, "x2_failed":c["second_reject"],
            "x2_failure_given_verified":ratio(c["second_reject"],second),
            "x2_failure_per_x1_verification":ratio(c["second_reject"],total),
            "x2_predictions_compared_to_final":c["audit_q2_full_comparisons"] if starts_observed else None,
            "x2_prediction_failures_all":c["audit_q2_full_mismatches"] if starts_observed else None,
            "x2_prediction_failure_rate_all":ratio(c["audit_q2_full_mismatches"],c["audit_q2_full_comparisons"]) if starts_observed else None,
            "x1_miss_without_x2":c["second_skip"],
            "x1_readouts":c["audit_q1_readouts"] if starts_observed else None,
            "x2_readouts":c["audit_q2_readouts"], "x2_distinct_proposals":c["audit_q2_proposals"],
            "x2_readout_per_x1_readout":ratio(c["audit_q2_readouts"],c["audit_q1_readouts"]) if starts_observed else None,
            "x2_branch_starts":c["audit_q2_branch_starts"],
            "x2_start_given_readout":ratio(c["audit_q2_branch_starts"],c["audit_q2_readouts"]),
            "x2_distinct_given_readout":ratio(c["audit_q2_proposals"],c["audit_q2_readouts"]),
            "x1_branch_starts":c["audit_q1_branch_starts"] if starts_observed else None,
            "x2_to_x1_branch_starts":ratio(c["audit_q2_branch_starts"],c["audit_q1_branch_starts"]) if starts_observed else None,
            "x2_verified_per_x1_verification":ratio(second,total)}
    if kind == "wfd_cuda_graph":
        return {**common, "verified":c["n_drafts_proposed"], "accepted":c["n_drafts_accepted"],
            "failed":c["n_drafts_rejected"], "rollbacks":c["n_rollback_events"],
            "failure_rate":ratio(c["n_drafts_rejected"],c["n_drafts_proposed"])}
    events = c["chain_verification_events"]
    hits = sum(length * count for length,count in histogram.items())
    positive = sum(count for length,count in histogram.items() if length > 0)
    return {**common, "verification_events":events,
        "accepted_copy_tokens":hits, "mean_accepted_copy_length":ratio(hits,events),
        "positive_hit_events":positive, "mean_length_given_positive":ratio(hits,positive),
        "mean_length_given_copy_comparison":ratio(hits,c["audit_chain_compared_blocks"]),
        "blocks_without_copy_comparison":events-c["audit_chain_compared_blocks"],
        "committed_tokens":c["chain_committed_tokens"],
        "mean_committed_tokens_per_verification":ratio(c["chain_committed_tokens"],events),
        "branch_restarts":c["chain_restarts"],
        "continuation_decisions":c["chain_restarts"]+c["chain_continues"],
        "branch_restart_rate":ratio(c["chain_restarts"],c["chain_restarts"]+c["chain_continues"]),
        "copy_token_comparisons":c["audit_chain_token_comparisons"],
        "copy_token_mismatches":c["audit_chain_token_mismatches"],
        "copy_token_failure_rate":ratio(c["audit_chain_token_mismatches"],c["audit_chain_token_comparisons"]),
        "blocks_with_copy_comparisons":c["audit_chain_compared_blocks"],
        "blocks_with_copy_mismatch":c["audit_chain_mismatched_blocks"],
        "copy_block_failure_given_comparison":ratio(c["audit_chain_mismatched_blocks"],c["audit_chain_compared_blocks"]),
        "native_final_lane_rows":c["verified_proposals"],
        "native_final_lane_first_reject_flags":c["first_reject"],
        "native_first_reject_flags_per_final_lane":ratio(c["first_reject"],c["verified_proposals"]),
        "acceptance_length_histogram":dict(sorted(histogram.items()))}


def main():
    references = reference_records(ROOT / "results/a800_20261125/full/reference")
    profiles, grouped, source_checksums = {}, defaultdict(list), {}
    for kind,(directory,method) in SOURCES.items():
        records=[]
        for status_path in sorted(directory.glob(f"{method}_*.status.json")):
            status=read_json(status_path);job=status["job"]
            assert status["status"] == "ok" and job["batch_size"] == 1 and job["repeats"] == 3
            assert job["max_new_tokens"] == 128 and job["mode"] == "greedy"
            rows=[json.loads(line) for line in Path(job["output"]).read_text().splitlines() if line.strip()]
            rows=[r for r in rows if not r["baseline"]]
            expected={(f"{dataset}:{index}",repeat) for dataset in ("gsm8k","math500") for index in range(5) for repeat in range(3)}
            assert len(rows)==30 and {(r["sample_id"],r["repeat"]) for r in rows}==expected
            if kind=="loopspec_x1_x2":assert job["draft_depth"]==1 and job["second_draft_depth"]==2
            if kind=="loopspec_x1_only":assert job.get("second_draft_depth") is None
            source_checksums[str(Path(job["output"]).relative_to(ROOT))]=hashlib.sha256(Path(job["output"]).read_bytes()).hexdigest()
            for r in rows:
                assert len(r["token_ids"])==1 and len(r["token_ids"][0])==128
                assert digest(r["input_ids"])==r["input_sha256"]
                assert r["model_manifest_sha256"]==status["model_identity"]["manifest_sha256"]
                expected_tokens=references[(r["model"],r["sample_id"],r["input_sha256"],r["model_manifest_sha256"])]
                r["reference_exact_match"]=r["token_ids"][0]==expected_tokens
                m=r if kind=="wfd_cuda_graph" else r["native_decode_metrics"]
                if kind=="wfd_cuda_graph":
                    assert m["n_drafts_proposed"]==m["n_drafts_accepted"]+m["n_drafts_rejected"]
                    assert m["n_rollback_events"]==m["n_drafts_rejected"]
                    assert r["cuda_graph"]
                else:
                    assert m["first_reject"]==m["second_accept"]+m["second_reject"]+m["second_skip"]
                    if "verified_proposals" in m:assert m["verified_proposals"]==m["first_accept"]+m["first_reject"]
                    if kind=="loopspec_x1_x2":
                        assert m["second_verifications"]==m["second_accept"]+m["second_reject"]
                        assert m["audit_q2_full_comparisons"]==m["verified_proposals"]
                        assert m["audit_q2_mismatches_when_x1_failed"]==m["second_reject"]+m["second_skip"]
                        assert m["audit_q2_full_mismatches"]>=m["audit_q2_mismatches_when_x1_failed"]
                        assert 0<=m["audit_q2_branch_starts"]<=m["audit_q2_proposals"]<=m["audit_q2_readouts"]
                    if kind=="copyloop":
                        hist={int(k):v for k,v in m["chain_acceptance_histogram"].items()}
                        assert sum(hist.values())==m["chain_verification_events"]
                        assert sum(k*v for k,v in hist.items())==m["audit_chain_token_comparisons"]-m["audit_chain_token_mismatches"]
                        assert m["audit_chain_token_mismatches"]==m["audit_chain_mismatched_blocks"]<=m["audit_chain_compared_blocks"]
                        assert m["chain_restarts"]+m["chain_continues"]==m["chain_verification_events"]-1
                        assert m["chain_committed_tokens"]==127
                records.append(r)
                grouped[kind,r["model"],r["draft_depth"],r["dataset"]].append(r)
        assert len(records)==(60 if kind=="loopspec_x1_x2" else 120),(kind,len(records))
        profiles[kind]=records
    old_copy={}
    for p in (ROOT/"results/latency_ouro_pilot/main").glob("copyloop_*.jsonl"):
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if not r["baseline"]:old_copy[r["model"],r["draft_depth"],r["sample_id"],r["repeat"]]=r
    for r in profiles["copyloop"]:
        old=old_copy[r["model"],r["draft_depth"],r["sample_id"],r["repeat"]]
        assert r["token_ids"]==old["token_ids"],"Counter-only run changed CopyLoop output"
        for key in ("first_accept","first_reject","chain_acceptance_histogram","chain_verification_events","chain_committed_tokens","chain_continues","chain_restarts"):
            assert r["native_decode_metrics"][key]==old["native_decode_metrics"][key],key
    totals={kind:reduce_rows(kind,records) for kind,records in profiles.items()}
    rows=[{"model":model,"draft_depth":depth,"dataset":dataset,**reduce_rows(kind,records)}
          for (kind,model,depth,dataset),records in sorted(grouped.items())]
    manifests={}
    for name in ("loopspec","copyloop_ouro14","copyloop_ouro26"):
        directory=ROOT/("local/speculation_audit_backends_v2" if name=="loopspec" else "local/speculation_audit_backends")/name
        manifest=read_json(directory/"audit_manifest.json")
        for filename,checksum in manifest["patched_files"].items():
            assert hashlib.sha256((directory/filename).read_bytes()).hexdigest()==checksum
        manifests[name]={"native_commit":manifest["native_commit"],"instrumentation_sha256":manifest["instrumentation_sha256"],
                         "modified_files":[k for k,v in manifest["patched_files"].items() if manifest["native_files"].get(k)!=v]}
    audit={"all_counter_checks_passed":True,"requests_by_profile":{k:len(v) for k,v in profiles.items()},
           "copyloop_counter_only_outputs_and_existing_counters_unchanged":True,
           "models":["ouro-1.4b","ouro-2.6b"],"datasets":["gsm8k","math500"],"batch_size":1,
           "samples_per_dataset":5,"repeats":3,"max_new_tokens":128,"new_requests_in_report":180,"reused_requests":240,
           "initial_dual_diagnostic_requests_archived_not_combined":60,
           "aggregation":"sum event numerators / sum matching event denominators; repetitions are not independent samples",
           "backend_manifests":manifests,"request_file_sha256":source_checksums}
    result={"totals":totals,"rows":rows,"audit":audit}
    write_json(BASE/"summary.json",result)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (BASE/"counters.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for row in rows:writer.writerow({k:(json.dumps(v,sort_keys=True) if isinstance(v,dict) else v) for k,v in row.items()})
    write_report(result)
    destination=ROOT/"docs/benchmarks/speculation_20261126"
    destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/"summary.json",result)
    (destination/"counters.csv").write_bytes((BASE/"counters.csv").read_bytes())
    print(json.dumps(totals,indent=2),flush=True)


def percent(value):
    return "—" if value is None else f"{100*value:.2f}%"


def fraction(n,d):
    return f"{n}/{d} = {percent(ratio(n,d))}" if d else "—（分母为 0）"


def write_report(result):
    totals,rows=result["totals"],result["rows"]
    ls,wfd,copy=totals["loopspec_x1_x2"],totals["wfd_cuda_graph"],totals["copyloop"]
    lines=["# 投机命中与验证失败统计（A800，2026-11-26）","",
        "Ouro-1.4B/2.6B；GSM8K/MATH-500 各原始前 5 题；greedy、FP16、batch=1、固定 128 输出 token、每题 3 次重复。"
        "以下概率都是本组实测事件频率，按计数求和后相除；重复请求和同一序列内的事件不是独立样本，不能据此推断总体置信区间。","",
        "原报告的 LoopSpec 第1次或第2次循环后采样 是两个独立的 x1 深度配置，没有开启 x2。本次另测 `--first 1 --second 2`，用于回答真正双候选模式的统计。"
        "双候选共 60 请求，其他每类 120 请求；Wavefront 使用最近报告的真实 CUDA Graph 路径。包含序列参考不一致的配置用于诊断，命中失败不等于输出错误或数学答题错误。","",
        "## 1. LoopSpec：x1=深度 1，x2=深度 2 的补测","",
        "| 指标 | 次数 / 分母与比例 |","| --- | --- |",
        f"| x1 命中失败 | {fraction(ls['x1_failed'],ls['x1_verified'])} |",
        f"| x1 失败后，被 x2 命中 | {fraction(ls['x1_miss_x2_hit'],ls['x1_failed'])} |",
        f"| x2 预测失败（不论 x1 是否命中，全部最终验证） | {fraction(ls['x2_prediction_failures_all'],ls['x2_predictions_compared_to_final'])} |",
        f"| x2 验证失败（已进入 x2 验证为条件） | {fraction(ls['x2_failed'],ls['x2_verified'])} |",
        f"| x2 验证失败占全部最终验证 | {fraction(ls['x2_failed'],ls['x1_verified'])} |",
        f"| x2 分支实际启动 / x2 读出机会 | {fraction(ls['x2_branch_starts'],ls['x2_readouts'])} |",
        f"| 执行 x2 读出的 lane / 执行 x1 读出的 lane | {fraction(ls['x2_readouts'],ls['x1_readouts'])} |",
        f"| x2 产生不同于 x1 的候选 / x2 读出机会 | {fraction(ls['x2_distinct_proposals'],ls['x2_readouts'])} |",
        f"| 最终进入 x2 验证 / 全部最终验证 | {fraction(ls['x2_verified'],ls['x1_verified'])} |",
        f"| x1 失败时没有可验证 x2 | {fraction(ls['x1_miss_without_x2'],ls['x1_failed'])} |","",
        "x2 的“读出”是执行第二深度的候选预测；“实际启动”是该候选对应的子分支确实进入下一轮 pre/GPU 计算。"
        "不同候选可能因预算结束或其他分支验证失败而在执行前被剪掉，所以候选产生数与实际启动数分别计数。"
        f"若以 x1 分支实际启动数为分母，x2/x1 启动工作量比为 {fraction(ls['x2_branch_starts'],ls['x1_branch_starts'])}。"
        "最终启用 x2 验证不同于提前启动 x2，不能用 second_verifications 冒充启动数。","",
        "x2 总体预测失败率直接把每个 lane 的二级读出与该 lane 最终完整深度预测比较，包含 x1 已命中的情况，也包含 x2 与 x1 相同而未生成独立分支的情况。条件验证失败率仅统计 x1 失败且存在不同 x2 候选的子集。","",
        "| 模型 | 数据集 | x1 失败 | x1 失败后 x2 命中 | x2 总体预测失败 | x2 条件验证失败 | x2 分支启动 / 二级读出 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if r["profile"]=="loopspec_x1_x2":
            lines.append(f"| {r['model']} | {r['dataset']} | {fraction(r['x1_failed'],r['x1_verified'])} | {fraction(r['x1_miss_x2_hit'],r['x1_failed'])} | {fraction(r['x2_prediction_failures_all'],r['x2_predictions_compared_to_final'])} | {fraction(r['x2_failed'],r['x2_verified'])} | {fraction(r['x2_branch_starts'],r['x2_readouts'])} |")
    old=totals["loopspec_x1_only"]
    lines += ["",f"原 x1-only 矩阵（包含 x1 分别在第1次或第2次循环后采样）的失败为 {fraction(old['x1_failed'],old['x1_verified'])}。x2 未开启，启动数为 0；x2 验证失败率的分母为 0，不能写成实测 0% 失败。此矩阵与补测深度构成不同，不直接比较混合总比例。","",
        "## 2. Wavefront：真实草稿接受与回滚","",
        f"失败次数/验证次数：**{fraction(wfd['failed'],wfd['verified'])}**；回滚 {wfd['rollbacks']} 次。分母仅包括真实草稿比较，不包括 prefill 首 token。","",
        "| 模型 | 深度 | 数据集 | 验证失败 |","| --- | ---: | --- | --- |"]
    for r in rows:
        if r["profile"]=="wfd_cuda_graph":lines.append(f"| {r['model']} | {r['draft_depth']} | {r['dataset']} | {fraction(r['failed'],r['verified'])} |")
    lines += ["","## 3. CopyLoop：命中 block 长度与验证失败","",
        f"原生 block 命中直方图的匹配前缀 m 共 {copy['accepted_copy_tokens']} 个 token、{copy['verification_events']} 次验证，"
        f"**每次验证平均命中 {copy['mean_accepted_copy_length']:.4f} 个拷贝 token**（含 m=0）。"
        f"只在 m>0 的 {copy['positive_hit_events']} 次中计算，平均为 {copy['mean_length_given_positive']:.4f}。"
        f"只在实际存在拷贝比较的 {copy['blocks_with_copy_comparisons']} 个 block 中计算（含比较失败），平均为 {copy['mean_length_given_copy_comparison']:.4f}。"
        f"包括完整深度给出的 gold/修正 token 后，每次验证实际提交 {copy['committed_tokens']}/{copy['verification_events']} = {copy['mean_committed_tokens_per_verification']:.4f} 个 token；这不是纯拷贝命中长度。","",
        "| 失败口径 | 次数 / 分母与比例 |","| --- | --- |",
        f"| 验证后不能续用投机分支，需重启 | {fraction(copy['branch_restarts'],copy['continuation_decisions'])} |",
        f"| 拷贝 block 内 token 比较失败 | {fraction(copy['copy_token_mismatches'],copy['copy_token_comparisons'])} |",
        f"| 有拷贝比较的 block 中出现失败 | {fraction(copy['blocks_with_copy_mismatch'],copy['blocks_with_copy_comparisons'])} |",
        f"| 附：原生 first_reject / 所有 final lane | {fraction(copy['native_final_lane_first_reject_flags'],copy['native_final_lane_rows'])} |","",
        "重启率的分母为 chain_continues+chain_restarts，排除每个请求最后一次无需续用分支的验证。"
        "拷贝比较失败则只统计沿实际提交路径发生的拷贝 token 比较；每个 block 遇到首个失败便停止。"
        "所有 final lane 计数还包含已执行但最后没有提交的并行结果，以及没有保存独立 x1 候选的拷贝 lane；其原生 first_reject 比例不是严格的候选匹配失败率，不能与前三种口径混用。"
        "命中长度为 0 既可能没有拷贝比较，也可能第一次比较失败，不能把 m=0 的比例当作验证失败率。","",
        f"本轮 {copy['blocks_without_copy_comparison']}/{copy['verification_events']} = {percent(ratio(copy['blocks_without_copy_comparison'],copy['verification_events']))} 的验证事件没有拷贝 token 比较，因此包含全部事件的平均 m 较低。","",
        "| 模型 | 深度 | 数据集 | 平均命中拷贝长度 m | 平均实际提交 | 验证后重启 | 拷贝 token 比较失败 |",
        "| --- | ---: | --- | ---: | ---: | --- | --- |"]
    for r in rows:
        if r["profile"]=="copyloop":lines.append(f"| {r['model']} | {r['draft_depth']} | {r['dataset']} | {r['mean_accepted_copy_length']:.4f} | {r['mean_committed_tokens_per_verification']:.4f} | {fraction(r['branch_restarts'],r['continuation_decisions'])} | {fraction(r['copy_token_mismatches'],r['copy_token_comparisons'])} |")
    lines += ["","### CopyLoop 命中长度分布","","| 命中拷贝 token 数 m | 验证次数 |","| ---: | ---: |"]
    lines += [f"| {k} | {v} |" for k,v in copy["acceptance_length_histogram"].items()]
    lines += ["","## 记录与审计","",
        "新增计数只在项目 local/ 中的原生后端副本增加 CPU 整数计数，上游 submodule、GPU 数学计算和接受/分支选择未改写。"
        "CopyLoop 新运行的 120 个完整输出和既有计数均与原延迟运行逐项一致。模型 manifest、输入哈希、样本/重复覆盖、计数守恒以及匹配前缀直方图与比较次数均已校验。"
        "诊断运行耗时不替换原性能表。","",
        "[完整计数 CSV](benchmarks/speculation_20261126/counters.csv)、[汇总与审计/来源哈希](benchmarks/speculation_20261126/summary.json)。"
        "原始请求和后端副本位于本机 results/speculation_audit_20261126/ 与 local/speculation_audit_backends/；"
        "LoopSpec 最终补测使用 loopspec_dual_extended 与 local/speculation_audit_backends_v2/loopspec，初轮 loopspec_dual 的 60 个请求另行保留、不混入。"
        "Wavefront 与原 x1-only 记录复用 results/latency_ouro_pilot/main。Huginn 未纳入此次统计。",""]
    text="\n".join(lines)
    (BASE/"report.md").write_text(text)
    update_section("counters", text)
    write_legacy_redirect("speculation_statistics.md", "expanded_counters")


if __name__=="__main__":
    main()
