"""Publish one performance table, with WFD graph results and explicit coverage."""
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
    assert len(current) == len(latency) == 32
    rows = []
    for model, depth, batch, dataset, method in itertools.product(
        ("ouro-1.4b", "ouro-2.6b"), (1, 2), (1, 2, 4), ("gsm8k", "math500"), METHODS
    ):
        row = dict(zip(KEYS, (model, depth, batch, dataset, method)))
        row.update(ttft_milliseconds=None, tpot_milliseconds=None,
                   request_tokens_per_second=None, eligible_for_ranking=None)
        if batch == 1:
            measured = current[model, depth, batch, dataset, method]
            for field in ("ttft_milliseconds", "tpot_milliseconds", "request_tokens_per_second"):
                assert measured[field] > 0
                row[field] = measured[field]
            row.update(status=measured["status"], source="latency_ouro_20261125",
                       eligible_for_ranking=measured["eligible_for_ranking"])
        elif method == "loopcache":
            measured = old[model, depth, batch, dataset, method]
            row.update(status="latency_not_measured", source="a800_20261125",
                       request_tokens_per_second=measured["request_tokens_per_second"],
                       eligible_for_ranking=measured["eligible_for_ranking"])
        else:
            # Never substitute the old batch>1 eager WFD numbers for graph results.
            row.update(status="unsupported", source="")
        row["execution"] = "cuda_graph_R" if method == "wfd" else "native"
        rows.append(row)
    return rows


def render_comparison(rows):
    lines = [
        "# 四方法统一对比", "",
        "每行固定模型、草稿深度、batch 和数据集，四种方法分别列出 TTFT（ms）、"
        "TPOT（ms/token）和请求吞吐量（整个 batch 的总输出 token/s）。WFD 列全部采用核心 R 的 CUDA Graph 路径。", "",
        "batch=1 的三项指标均来自同一轮 3 次重复的延迟实验，吞吐量也使用该轮完整请求耗时，"
        "不与早期吞吐或独立 Graph A/B 的耗时拼接。batch=2/4 仅 LoopCache 有历史吞吐（标 *，5 次重复），"
        "其 TTFT/TPOT 未测。WFD 图实现及 LoopSpec/CopyLoop 当前不支持 batch=2/4，三项均标“不支持”。", "",
        "所有 prefill 均为 eager；FP16、greedy、目标四循环、固定输出 128 token；GSM8K/MATH-500 各原始前 5 题。"
        "每题先对重复取中位数，TTFT/TPOT 再对五题取均值；吞吐量以总输出 token 除以各题请求耗时中位数之和。"
        "WFD/LoopCache 测 engine 时间，LoopSpec/CopyLoop 测客户端时间。LoopCache 首 token 之后的请求内图捕获计入 TPOT。"
        "LoopSpec 使用原 x1-only 配置，双候选补测见命中统计。"
        "† 表示完整序列校验存在差异，该组不参与严格速度排名。", "",
    ]
    headers = ["模型", "深度", "batch", "数据集"]
    for label in LABELS:
        headers += [label + " TTFT", label + " TPOT", label + " tok/s"]
    lines += ["| " + " | ".join(headers) + " |",
              "| " + " | ".join(["---", "---:", "---:", "---"] + ["---:"] * 12) + " |"]
    for offset in range(0, len(rows), 4):
        group = rows[offset:offset + 4]
        first = group[0]
        cells = [first["model"], str(first["draft_depth"]), str(first["batch_size"]), first["dataset"]]
        for row in group:
            if row["status"] == "unsupported":
                cells += ["不支持"] * 3
                continue
            suffix = " †" if row["eligible_for_ranking"] is False else ""
            for field, precision in (("ttft_milliseconds", 2), ("tpot_milliseconds", 3), ("request_tokens_per_second", 2)):
                value = row[field]
                if value is None:
                    cells.append("未测")
                else:
                    historic = " *" if row["source"] == "a800_20261125" else ""
                    cells.append(f"{value:.{precision}f}" + historic + suffix)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "[本表完整 CSV](benchmarks/a800_20261125/unified_comparison.csv)；"
              "[batch=1 测量与校验](benchmarks/latency_ouro_20261125/summary.json)、"
              "[延迟审计](benchmarks/latency_ouro_20261125/audit.json)、"
              "[历史 batch=2/4 吞吐来源](benchmarks/a800_20261125/comparison.csv)。"
              "复现汇总：加载 `scripts/project_env.sh` 后运行 "
              "`.venvs/tools/bin/python scripts/publish_a800_comparison.py`。", ""]
    return "\n".join(lines)


def publish_comparison():
    latency = read_json(ROOT / "docs/benchmarks/latency_ouro_20261125/summary.json")["results"]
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
