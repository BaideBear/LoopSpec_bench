"""Publish grouped performance tables with WFD graph results and explicit coverage."""
import csv
import io
import itertools

from bench.a800_report import update_section
from bench.common import ROOT, read_json

METHODS = ("wfd", "loopspec", "copyloop", "loopcache")
LABELS = ("WFD CUDA Graph", "LoopSpec", "CopyLoop", "LoopCache")
KEYS = ("model", "draft_depth", "batch_size", "dataset", "method")


def comparison_rows(latency, historical):
    current = {tuple(r[k] for k in KEYS): r for r in latency}
    old = {tuple(r[k] for k in KEYS): r for r in historical}
    assert len(current) == len(latency)
    rows = []
    models = [m for m in ("ouro-1.4b", "ouro-2.6b", "huginn-3.5b") if any(r["model"] == m for r in latency)]
    datasets = [d for d in ("gsm8k", "math500", "humaneval") if any(r["dataset"] == d for r in latency)]
    axes = ((model, depth, batch, dataset, method) for model in models
            for depth, batch, dataset, method in itertools.product(
                (8, 16) if model == "huginn-3.5b" else (1, 2), (1, 2, 4), datasets, METHODS))
    for model, depth, batch, dataset, method in axes:
        row = dict(zip(KEYS, (model, depth, batch, dataset, method)))
        row.update(ttft_milliseconds=None, tpot_milliseconds=None,
                   request_tokens_per_second=None, eligible_for_ranking=None,
                   paired_request_speedup=None, historical_own_ar_speedup=None,
                   historical_ar_eligible_for_ranking=None, historical_ar_execution="",
                   historical_ar_source="")
        if (model, depth, batch, dataset, method) in current:
            measured = current[model, depth, batch, dataset, method]
            for field in ("ttft_milliseconds", "tpot_milliseconds", "request_tokens_per_second"):
                assert measured[field] > 0
                row[field] = measured[field]
            row.update(status=measured["status"], source=measured.get("source", "latency_ouro_20261125"),
                       eligible_for_ranking=measured["eligible_for_ranking"],
                       paired_request_speedup=measured.get("paired_request_speedup"))
        elif method == "loopcache" and (model, depth, batch, dataset, method) in old:
            measured = old[model, depth, batch, dataset, method]
            row.update(status="latency_not_measured", source="a800_20261125",
                       request_tokens_per_second=measured["request_tokens_per_second"],
                       eligible_for_ranking=measured["eligible_for_ranking"])
        elif batch > 1 and method != "loopcache":
            # Never substitute the old batch>1 eager WFD numbers for graph results.
            row.update(status="unsupported", source="")
        else:
            row.update(status="not_measured", source="")
        previous = old.get((model, depth, batch, dataset, method), {})
        speedup = previous.get("own_ar_speedup")
        if row["status"] not in ("unsupported", "not_measured") and speedup not in (None, ""):
            row.update(historical_own_ar_speedup=float(speedup),
                       historical_ar_eligible_for_ranking=previous["eligible_for_ranking"],
                       historical_ar_execution="eager_R" if method == "wfd" else "native",
                       historical_ar_source="a800_20261125")
        row["execution"] = "cuda_graph_R" if method == "wfd" else "native"
        row["dtype"] = "bfloat16" if model == "huginn-3.5b" else "float16"
        row["total_depth"] = 32 if model == "huginn-3.5b" else 4
        rows.append(row)
    return rows


def render_comparison(rows):
    lines = [
        "# 四方法统一对比", "",
        "每张表固定模型、batch 和草稿采样时机，四种方法各占一行，横向对比 GSM8K、MATH-500、HumanEval 三个数据集的 "
        "TTFT（ms）、TPOT（ms/token）、请求吞吐量（整个 batch 的总输出 token/s）和同框架 AR 加速比。"
        "WFD 的 TTFT、TPOT、吞吐量全部采用核心 R 的 CUDA Graph 路径。", "",
        "各组已测的三项指标均来自对应一轮 3 次重复的延迟实验，吞吐量也使用该轮完整请求耗时，"
        "不与早期吞吐或独立 Graph A/B 的耗时拼接。标 * 的 LoopCache batch=2/4 为历史吞吐（5 次重复），"
        "对应 TTFT/TPOT 未测；其余已补测 batch 使用同轮三项指标。WFD 图实现及 LoopSpec/CopyLoop 当前不支持 batch=2/4，三项均标“不支持”。", "",
        "所有 prefill 均为 eager；greedy、固定输出 128 token；每个数据集各原始前 5 题。"
        "Ouro 使用 FP16、目标四循环、分别在第1次或第2次循环后采样草稿；Huginn 使用 BF16、目标 32 循环、分别在第8次或第16次循环后采样草稿。"
        "每题先对重复取中位数，TTFT/TPOT 再对五题取均值；吞吐量以总输出 token 除以各题请求耗时中位数之和。"
        "WFD/LoopCache 测 engine 时间，LoopSpec/CopyLoop 测客户端时间。LoopCache 首 token 之后的请求内图捕获计入 TPOT。"
        "LoopSpec 使用 x1-only 配置；CopyLoop 的 k=6。Huginn 各框架共用固定 seed、按绝对位置索引的 FP32 截断正态状态库，再转换为 BF16，"
        "防止调度顺序影响随机初始化。HumanEval 使用固定版本的函数补全提示词，仅测性能及参考序列一致性，未执行单元测试、未测 pass@1。"
        "† 表示完整序列校验存在差异，该组不参与严格速度排名。", "",
        "AR 加速比定义为同方法配对 AR 与投机请求耗时中位数总和之比，包含 prefill。"
        "当前延迟轮未测配对 AR；表内“历史”倍率直接保留自 2026-11-25 的配对测量，不使用旧 AR 耗时重算当前倍率。"
        "WFD 的历史倍率额外标注 eager，不能当作当前 CUDA Graph 加速比。未有配对 AR 的配置标“未测”，"
        "LoopCache 原公开 batch API 没有合格同路径 AR。历史倍率的 † 按历史校验结果标注。", "",
    ]
    datasets = [d for d in ("gsm8k", "math500", "humaneval") if any(r["dataset"] == d for r in rows)]
    dataset_labels = {"gsm8k": "GSM8K", "math500": "MATH-500", "humaneval": "HumanEval"}
    groups = {}
    for row in rows:
        group = groups.setdefault((row["model"], row["draft_depth"], row["batch_size"]), {})
        group[row["dataset"], row["method"]] = row
    headers = ["方法"]
    for dataset in datasets:
        headers += [dataset_labels[dataset] + " " + metric for metric in ("TTFT", "TPOT", "tok/s", "AR 加速比")]
    for (model, depth, batch), group in groups.items():
        lines += [f"## {model} · batch={batch} · 第{depth}次循环后采样", "",
                  "| " + " | ".join(headers) + " |",
                  "| " + " | ".join(["---"] + ["---:"] * (4 * len(datasets))) + " |"]
        for method, label in zip(METHODS, LABELS):
            cells = [label]
            for dataset in datasets:
                row = group[dataset, method]
                if row["status"] in ("unsupported", "not_measured"):
                    cells += ["不支持" if row["status"] == "unsupported" else "未测"] * 4
                    continue
                suffix = " †" if row["eligible_for_ranking"] is False else ""
                for field, precision in (("ttft_milliseconds", 2), ("tpot_milliseconds", 3), ("request_tokens_per_second", 2)):
                    value = row[field]
                    if value is None:
                        cells.append("未测")
                    else:
                        historic = " *" if row["source"] == "a800_20261125" else ""
                        cells.append(f"{value:.{precision}f}" + historic + suffix)
                if row["paired_request_speedup"] is not None:
                    cells.append(f"{row['paired_request_speedup']:.2f}×" + suffix)
                elif row["historical_own_ar_speedup"] is not None:
                    execution = "（eager）" if row["historical_ar_execution"] == "eager_R" else ""
                    historical_suffix = " †" if row["historical_ar_eligible_for_ranking"] is False else ""
                    cells.append(f"历史 {row['historical_own_ar_speedup']:.2f}×" + execution + historical_suffix)
                else:
                    cells.append("未测")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["[各表完整 CSV](benchmarks/a800_20261125/unified_comparison.csv)；"
              "[batch=1 测量与校验](benchmarks/latency_ouro_20261125/summary.json)、"
              "[延迟审计](benchmarks/latency_ouro_20261125/audit.json)、"
              "[历史 batch=2/4 吞吐来源](benchmarks/a800_20261125/comparison.csv)。"
              "复现汇总：加载 `scripts/project_env.sh` 后运行 "
              "`.venvs/tools/bin/python scripts/publish_a800_comparison.py`。", ""]
    if any(row["source"].startswith("huginn_humaneval_") for row in rows):
        lines += ["[Huginn / HumanEval 新测量汇总](benchmarks/huginn_humaneval_20261126/summary.json)、"
                  "[完整性与来源审计](benchmarks/huginn_humaneval_20261126/audit.json)、"
                  "[Huginn 模型与适配源码哈希](benchmarks/huginn_humaneval_20261126/provenance.json)。", ""]
    return "\n".join(lines)


def publish_comparison():
    latency = read_json(ROOT / "docs/benchmarks/latency_ouro_20261125/summary.json")["results"]
    expanded = ROOT / "docs/benchmarks/huginn_humaneval_20261126/summary.json"
    if expanded.exists():
        latency = latency + read_json(expanded)["results"]
    with (ROOT / "docs/benchmarks/a800_20261125/comparison.csv").open() as stream:
        historical = list(csv.DictReader(stream))
    for row in historical:
        for key in ("draft_depth", "batch_size"):
            row[key] = int(row[key])
        row["request_tokens_per_second"] = float(row["request_tokens_per_second"]) if row["request_tokens_per_second"] else None
        row["eligible_for_ranking"] = row["eligible_for_ranking"] == "True"
    rows = comparison_rows(latency, historical)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (ROOT / "docs/benchmarks/a800_20261125/unified_comparison.csv").write_text(stream.getvalue())
    update_section("comparison", render_comparison(rows))
    return rows
