import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics

from .common import project_path, read_json, write_json


def reference_records(directory):
    indexed = {}
    if directory is None:
        return indexed
    for path in directory.glob("*.status.json"):
        status = read_json(path)
        if status["status"] != "ok" or status["job"]["method"] != "reference":
            continue
        for line in Path(status["job"]["output"]).read_text().splitlines():
            record = json.loads(line)
            if record.get("model_manifest_sha256"):
                key = record["model"], record["sample_id"], record["input_sha256"], record["model_manifest_sha256"]
                indexed[key] = record["token_ids"][0]
    return indexed


def summarize(directory, reference=None, methods=None):
    summaries = []
    references = reference_records(reference)
    statuses = [read_json(path) for path in sorted(directory.glob("*.status.json"))]
    observed = {status["job"]["id"] for status in statuses}
    if (directory / "plan.json").exists():
        statuses.extend({"job": job, "status": "pending", "reason": "No worker status yet"}
                        for job in read_json(directory / "plan.json") if job["id"] not in observed)
    if methods is not None:
        statuses = [status for status in statuses if status["job"]["method"] in methods]
    for status in statuses:
        job = status["job"]
        if status["status"] != "ok":
            for dataset in job["datasets"]:
                summaries.append({"job_id": job["id"], "dataset": dataset, "method": job["method"],
                                  "model": job["model"], "draft_depth": job["draft_depth"],
                                  "batch_size": job["batch_size"], "mode": job["mode"],
                                  "status": status["status"], "reason": status.get("reason")})
            continue
        records = [json.loads(line) for line in Path(job["output"]).read_text().splitlines()]
        samples = read_json(job["samples"])["records"]
        for dataset in job["datasets"]:
            selected = [record for record in records if record["dataset"] == dataset]
            sample_ids = {sample["id"] for sample in samples if sample["dataset"] == dataset}
            expected = {(sample_id, repeat) for sample_id in sample_ids for repeat in range(job["repeats"])}
            baseline = {(record["sample_id"], record["repeat"]): record for record in selected if record["baseline"]}
            speculative = [record for record in selected if not record["baseline"]]
            actual = Counter((record["sample_id"], record["repeat"]) for record in speculative)
            baseline_counts = Counter((record["sample_id"], record["repeat"])
                                      for record in selected if record["baseline"])
            invalid = []
            if len(sample_ids) != job["samples_per_dataset"]:
                invalid.append("Sample count differs from configured dataset size")
            if set(actual) != expected or any(count != 1 for count in actual.values()):
                invalid.append("Speculative sample/repeat coverage is incomplete or duplicated")
            if job.get("measure_ar", True) and job["method"] not in ("loopcache", "reference") and (
                    set(baseline_counts) != expected or any(count != 1 for count in baseline_counts.values())):
                invalid.append("AR sample/repeat coverage is incomplete or duplicated")
            if any(len(record["token_ids"]) != job["batch_size"] or
                   any(len(tokens) != job["max_new_tokens"] for tokens in record["token_ids"]) or
                   record["output_tokens"] != job["batch_size"] * job["max_new_tokens"]
                   for record in selected):
                invalid.append("Output batch or token budget differs from configuration")
            if job.get("measure_latency") and any(
                    r.get("ttft_seconds") is None or not 0 <= r["ttft_seconds"] <= r["request_seconds"] or
                    (job["max_new_tokens"] > 1 and (r.get("tpot_seconds") is None or
                     abs(r["tpot_seconds"] - (r["request_seconds"] - r["ttft_seconds"]) / (job["max_new_tokens"] - 1)) > 1e-10))
                    for r in selected):
                invalid.append("First-token or per-output-token timing is missing or inconsistent")
            mismatches = []
            reference_mismatches = []
            reference_checked = 0
            timings = defaultdict(list)
            baseline_timings = defaultdict(list)
            decode_timings = defaultdict(list)
            baseline_decode_timings = defaultdict(list)
            tokens = {}
            for record in speculative:
                key = record["sample_id"]
                timings[key].append(record["request_seconds"])
                tokens[key] = record["output_tokens"]
                if record.get("decode_seconds"):
                    decode_timings[key].append(record["decode_seconds"])
                comparison = baseline.get((key, record["repeat"]))
                if comparison:
                    baseline_timings[key].append(comparison["request_seconds"])
                    if comparison.get("decode_seconds"):
                        baseline_decode_timings[key].append(comparison["decode_seconds"])
                    if comparison["token_ids"] != record["token_ids"]:
                        mismatches.append({"sample_id": key, "repeat": record["repeat"]})
                expected = references.get((record["model"], key, record["input_sha256"], record.get("model_manifest_sha256")))
                if expected is not None:
                    reference_checked += 1
                    if any(row != expected for row in record["token_ids"]):
                        differing = [(index, tokens) for index, tokens in enumerate(record["token_ids"])
                                     if tokens != expected]
                        first_divergence = min(next((position + 1 for position, (actual_token, expected_token)
                                                     in enumerate(zip(tokens, expected)) if actual_token != expected_token),
                                                    min(len(tokens), len(expected)) + 1)
                                               for _, tokens in differing)
                        reference_mismatches.append({"sample_id": key, "repeat": record["repeat"],
                                                     "batch_indices": [index for index, _ in differing],
                                                     "first_divergence_token": first_divergence})
            seconds = sum(statistics.median(values) for values in timings.values())
            baseline_seconds = sum(statistics.median(values) for values in baseline_timings.values())
            item = {"job_id": job["id"], "dataset": dataset, "method": job["method"], "model": job["model"],
                    "draft_depth": job["draft_depth"], "batch_size": job["batch_size"], "mode": job["mode"],
                    "status": "invalid_output" if invalid else "correctness_failed" if mismatches or reference_mismatches
                              else "unverified" if reference is not None and reference_checked != len(speculative) else "ok",
                    "complete": not invalid, "unique_samples": len(timings), "validation_errors": invalid,
                    "request_tokens_per_second": sum(tokens.values()) / seconds if seconds else None,
                    "paired_request_speedup": baseline_seconds / seconds if baseline_seconds and seconds else None,
                    "own_ar_checked": len(baseline) > 0, "mismatches": mismatches,
                    "reference_checked_requests": reference_checked,
                    "reference_total_requests": len(speculative),
                    "reference_mismatches": reference_mismatches,
                    "eligible_for_ranking": bool(speculative) and reference_checked == len(speculative)
                                            and not invalid and not mismatches and not reference_mismatches,
                    "timing_scope": sorted({record["timing_scope"] for record in speculative}),
                    "peak_allocated_bytes": max((record["peak_allocated_bytes"] for record in speculative
                                                 if record["peak_allocated_bytes"] is not None), default=None),
                    "note": "Fixed-token diagnostic; replicated prompts per batch; no full-dataset accuracy claim."}
            if decode_timings and all(len(decode_timings[key]) == len(values) for key, values in timings.items()):
                decode_seconds = sum(statistics.median(values) for values in decode_timings.values())
                item["decode_tokens_per_second"] = (sum(tokens.values()) - job["batch_size"] * len(tokens)) / decode_seconds
                if baseline_decode_timings and all(len(baseline_decode_timings[key]) == len(values)
                                                   for key, values in timings.items()):
                    baseline_decode_seconds = sum(statistics.median(values) for values in baseline_decode_timings.values())
                    item["paired_decode_speedup"] = baseline_decode_seconds / decode_seconds
            for source, destination in (("ttft_seconds", "ttft_milliseconds"), ("tpot_seconds", "tpot_milliseconds")):
                if speculative and all(r.get(source) is not None for r in speculative):
                    item[destination] = 1000 * statistics.mean(statistics.median(
                        r[source] for r in speculative if r["sample_id"] == sample) for sample in timings)
            item["latency_scope"] = sorted({r["latency_scope"] for r in speculative if r.get("latency_scope")})
            summaries.append(item)
    return summaries, Counter(status["status"] for status in statuses)


def write_comparison(directory, summaries, counts):
    methods = [method for method in ("wfd", "loopspec", "copyloop", "loopcache")
               if any(row["method"] == method for row in summaries)]
    if not methods:
        return
    grouped = defaultdict(dict)
    for row in summaries:
        if row["method"] in methods:
            key = tuple(row[field] for field in ("model", "dataset", "draft_depth", "batch_size", "mode"))
            grouped[key][row["method"]] = row
    statuses = {"unsupported": "不支持", "running": "运行中", "pending": "等待",
                "failed": "失败", "timeout": "超时", "oom": "显存不足", "interrupted": "中断"}
    row_counts = Counter(row["status"] for row in summaries)
    complete = all(status in ("ok", "unsupported") for status in counts)
    lines = ["# 四种原生方法对比", "",
             "矩阵状态：" + ("全部任务已结束。" if complete else "仍有任务未完成，当前为进度报告。"), "",
             "任务计数：`" + json.dumps(dict(counts), ensure_ascii=False) + "`", "",
             "数据集结果计数：`" + json.dumps(dict(row_counts), ensure_ascii=False) + "`", "",
             "† 表示输出与同方法 AR 或独立参考不一致；‡ 表示记录不完整或参考校验未覆盖全部请求。两者均不计入合格排名。", "",
             "吞吐按整个 batch 合计。batch 内是同一固定题目的多个副本，不代表不同题目的混合负载。", "",
             "各题先取重复测量耗时的中位数，再以总 token / 总耗时计算吞吐。AR 倍率为配对 AR 与投机耗时中位数之和的比值。", "",
             "LoopSpec/CopyLoop 的请求计时覆盖 HTTP 请求，WFD/LoopCache 覆盖进程内引擎调用；数值反映各自原生执行路径。", ""]
    plan_path = directory / "plan.json"
    if plan_path.exists():
        jobs = read_json(plan_path)
        if jobs:
            job = jobs[0]
            lines += [f"配置：{job['dtype']}，每份输出固定 {job['max_new_tokens']} token，"
                      f"每个数据集 {job['samples_per_dataset']} 题，每题重复 {job['repeats']} 次，"
                      f"预热 {job['warmup']} 次。仅为固定小样本性能诊断。", ""]
    header = "| 模型 | 数据集 | 草稿深度 | Batch | 模式 | " + " | ".join(methods) + " |"
    separator = "| " + " | ".join(["---"] * (5 + len(methods))) + " |"
    for metric, title in (("request_tokens_per_second", "请求吞吐 token/s（括号内为同方法 AR 倍率）"),
                          ("decode_tokens_per_second", "纯解码吞吐 token/s（排除第一个输出 token）"),
                          ("ttft_milliseconds", "TTFT（毫秒，含 prefill 至首个已提交 token）"),
                          ("tpot_milliseconds", "TPOT（毫秒/token，首 token 之后）")):
        lines += ["## " + title, "", header, separator]
        for key, rows in sorted(grouped.items()):
            cells = list(map(str, key))
            for method in methods:
                row = rows.get(method, {})
                if row.get("status") in statuses:
                    cells.append(statuses[row["status"]])
                    continue
                value = row.get(metric)
                cell = f"{value:.2f}" if value is not None else "—"
                if metric == "request_tokens_per_second" and value is not None:
                    speedup = row.get("paired_request_speedup")
                    cell += f" ({speedup:.2f}×)" if speedup is not None else " (AR —)"
                if row.get("status") == "correctness_failed":
                    cell += " †"
                elif value is not None and not row.get("eligible_for_ranking"):
                    cell += " ‡"
                cells.append(cell)
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["LoopCache 的公开 batch API 没有同路径 AR，故 AR 倍率缺失。缺少可靠原生 decode 分界的配置显示 —。", "",
              "TTFT/TPOT 每题先取重复中位数，再对原始题目取均值。TPOT=(完整请求耗时−TTFT)/(每份输出 token 数−1)，"
              "不把 batch 内副本作为独立样本。TTFT 包含 eager prefill，TPOT 排除首 token 之前的耗时；"
              "首 token 之后的请求内 graph 捕获成本仍计入 TPOT。服务端使用客户端 SSE 首 token 时间，进程内方法使用 engine 首 token 可用时间；"
              "未实际记录首 token 时刻的历史结果显示 —，不把 prefill_seconds 直接冒充 TTFT。", "",
              "## 输出一致性差异", "",
              "逐 token 检查针对固定输出序列；任务答案准确率及差异原因需独立评估。请求计数包含所有重复；参考比较逐一检查 batch 内每份输出。分歧位置从第一个输出 token 起按 1 编号。", "",
              "| 方法 | 模型 | 数据集 | 深度 | Batch | 同方法 AR 不一致请求 | 参考不一致请求 | 参考分歧样本@首个 token |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summaries:
        if row["status"] != "correctness_failed":
            continue
        differences = sorted({f"{item['sample_id']}@{item['first_divergence_token']}"
                              for item in row["reference_mismatches"]})
        own_ar = str(len(row["mismatches"])) if row["own_ar_checked"] else "—"
        lines.append(f"| {row['method']} | {row['model']} | {row['dataset']} | {row['draft_depth']} | "
                     f"{row['batch_size']} | {own_ar} | {len(row['reference_mismatches'])} | "
                     + ", ".join(differences) + " |")
    lines += ["", "详细校验差异、参考覆盖率和显存字段见 summary.json；逐请求数据与环境版本保留在同目录的 JSONL 和 status.json。", ""]
    (directory / "comparison.md").write_text("\n".join(lines))


def write_report(directory, summaries, counts, extra=None):
    directory = project_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "summary.json", {"job_status_counts": dict(counts), "results": summaries, **(extra or {})})
    fields = ["method", "model", "dataset", "draft_depth", "batch_size", "mode", "status",
              "request_tokens_per_second", "paired_request_speedup", "decode_tokens_per_second",
              "paired_decode_speedup", "eligible_for_ranking", "reference_checked_requests",
              "reference_total_requests", "timing_scope", "reason"]
    fields += ["ttft_milliseconds", "tpot_milliseconds", "latency_scope"]
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in summaries:
            writer.writerow({**row, "timing_scope": ",".join(row.get("timing_scope", [])),
                             "latency_scope": ",".join(row.get("latency_scope", []))})
    lines = ["# Native runtime benchmark results", "", "Job status: " + json.dumps(dict(counts)), "",
             "Batch replicates each fixed prompt; these are fixed-token throughput diagnostics.", "",
             "Reference-verified rows alone qualify for ranking; timing scopes remain distinct.", "",
             "| Method | Model | Dataset | Depth | Batch | Mode | Timing scope | Status | Request tok/s | Own AR speedup | Decode tok/s | Decode speedup | Reference | Eligible |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summaries:
        throughput = row.get("request_tokens_per_second")
        speedup = row.get("paired_request_speedup")
        decode_throughput = row.get("decode_tokens_per_second")
        decode_speedup = row.get("paired_decode_speedup")
        reference_status = ("mismatch" if row.get("reference_mismatches") else
                            "pass" if row.get("reference_checked_requests", 0) > 0 and
                            row["reference_checked_requests"] == row["reference_total_requests"] else "unverified")
        lines.append(f"| {row['method']} | {row['model']} | {row['dataset']} | {row['draft_depth']} | "
                     f"{row['batch_size']} | {row['mode']} | {', '.join(row.get('timing_scope', [])) or '—'} | {row['status']} | "
                     + (f"{throughput:.3f}" if throughput is not None else "—") + " | "
                     + (f"{speedup:.3f}" if speedup is not None else "—") + " | "
                     + (f"{decode_throughput:.3f}" if decode_throughput is not None else "—") + " | "
                     + (f"{decode_speedup:.3f}" if decode_speedup is not None else "—")
                     + f" | {reference_status} | {'yes' if row.get('eligible_for_ranking') else 'no'} |")
    (directory / "summary.md").write_text("\n".join(lines) + "\n")
    write_comparison(directory, summaries, counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=project_path)
    parser.add_argument("--reference", type=project_path)
    args = parser.parse_args()
    summaries, counts = summarize(args.directory, args.reference)
    write_report(args.directory, summaries, counts)
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
