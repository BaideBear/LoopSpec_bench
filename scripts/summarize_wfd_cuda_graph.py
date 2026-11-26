"""Audit the real WFD graph A/B measurements and write a portable summary."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import read_json, write_json
from bench.a800_report import update_section, write_legacy_redirect
from bench.report import reference_records

BASE = ROOT / "results/wfd_cuda_graph_ab_20261125"
ENGINES = ("eager", "graph_adapter_eager", "cuda_graph")
REPRODUCTION = r"""## 代码与复现

- [图执行实现](../bench/wfd_cuda_graph.py)；[可选配置](../configs/wfd_cuda_graph.json)。默认主矩阵仍使用原 eager 路径。
- [完整统计与审计](benchmarks/wfd_cuda_graph_20261125/summary.json)。其中包含运行源码哈希、每个配置的冷启动与捕获耗时。
- 通过标准 runner 的 8-token AR/投机验证：GSM8K 与 MATH-500 各 5 题均通过同路径 AR 与独立参考检查。它不替代上表 128-token 真实生成 A/B，也不是完整 128-token AR 性能测量。

标准 runner 的可选图配置：

```bash
source scripts/project_env.sh
.venvs/tools/bin/python -m bench.run --config configs/wfd_cuda_graph.json \
  --model-root "$BENCH_MODEL_ROOT" --samples "$BENCH_DATA_ROOT/loopspec_bench/fixed_samples.json" \
  --output results/wfd_cuda_graph_new --gpus 0,1,2,3 --execute
```

本次三引擎 A/B 的运行入口为 `scripts/run_wfd_graph_ab.sh <GPU> --model <ouro-1.4b|ouro-2.6b> --depth <1|2>`，每个配置仅运行一次，已有输出时拒绝覆盖。汇总命令为 `.venvs/tools/bin/python scripts/summarize_wfd_cuda_graph.py`。所有命令前均须加载 project_env.sh，GPU 应提前确认空闲。原始 A/B 文件位于本机 results/wfd_cuda_graph_ab_20261125，未纳入 Git。
"""


def summarize():
    records, statuses = [], []
    for model, depth in itertools.product(("ouro-1.4b", "ouro-2.6b"), (1, 2)):
        directory = BASE / f"{model}_d{depth}"
        if not (directory / "status.json").exists():
            return False
        status = read_json(directory / "status.json")
        if status["status"] == "failed":
            raise RuntimeError(status)
        if status["status"] != "ok":
            return False
        rows = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
        expected = {(engine, f"{dataset}:{index}", repeat)
                    for engine, dataset, index, repeat in itertools.product(ENGINES, ("gsm8k", "math500"), range(5), range(3))}
        assert len(rows) == 90 and {(r["engine"], r["sample_id"], r["repeat"]) for r in rows} == expected
        assert all(r["model"] == model and r["draft_depth"] == depth for r in rows)
        records.extend(rows)
        statuses.append(status)
    refs = reference_records(ROOT / "results/a800_20261125/full/reference")
    for row in records:
        assert len(row["token_ids"]) == 1 and len(row["token_ids"][0]) == row["output_tokens"] == 128
        assert row["timing_scope"] == "engine_request" and row["request_seconds"] > 0
        assert row["graph_setup_seconds_this_request"] == 0
        assert row["n_drafts_proposed"] == row["n_drafts_accepted"] + row["n_drafts_rejected"]
        assert row["n_rollback_events"] == row["n_drafts_rejected"]
        if row["engine"] == "cuda_graph":
            assert row["cuda_graph"] and row["graph_count"] == 15
            assert row["graph_replays_this_request"] == row["n_r_calls"] > 0
        else:
            assert not row["cuda_graph"] and row["graph_replays_this_request"] == 0
        reference = refs[(row["model"], row["sample_id"], row["input_sha256"], row["model_manifest_sha256"])]
        assert row["reference_exact_match"] == (row["token_ids"][0] == reference)
    pairs = {}
    for row in records:
        key = row["model"], row["draft_depth"], row["sample_id"], row["repeat"]
        pairs.setdefault(key, {})[row["engine"]] = row
    differences = []
    for key, group in pairs.items():
        graph, control = group["cuda_graph"], group["graph_adapter_eager"]
        for field in ("token_ids", "input_sha256", "model_manifest_sha256", "n_r_calls",
                      "n_drafts_proposed", "n_drafts_accepted", "n_drafts_rejected", "n_rollback_events"):
            if graph[field] != control[field]:
                differences.append({"key": key, "field": field})
    assert not differences, differences
    output_rows = []
    for model, depth, dataset in itertools.product(("ouro-1.4b", "ouro-2.6b"), (1, 2), ("gsm8k", "math500")):
        selected = [r for r in records if (r["model"], r["draft_depth"], r["dataset"]) == (model, depth, dataset)]
        by_engine, medians = {}, {}
        for engine in ENGINES:
            rows = [r for r in selected if r["engine"] == engine]
            samples = sorted({r["sample_id"] for r in rows})
            seconds = [statistics.median(r["request_seconds"] for r in rows if r["sample_id"] == sample) for sample in samples]
            medians[engine] = seconds
            by_engine[engine] = {"request_tokens_per_second": 128 * len(samples) / sum(seconds),
                                 "reference_exact_requests": sum(r["reference_exact_match"] for r in rows),
                                 "requests": len(rows), "rejected_drafts": sum(r["n_drafts_rejected"] for r in rows)}
        output_rows.append({"model": model, "draft_depth": depth, "dataset": dataset,
            "batch_size": 1, "engines": by_engine,
            "graph_vs_original_eager_speedup": sum(medians["eager"]) / sum(medians["cuda_graph"]),
            "graph_vs_same_adapter_eager_speedup": sum(medians["graph_adapter_eager"]) / sum(medians["cuda_graph"])})
    audit = {"records": len(records), "output_tokens": sum(r["output_tokens"] for r in records),
             "exact_graph_control_pairs": len(pairs), "graph_control_differences": differences,
             "real_graph_rejections": sum(r["n_drafts_rejected"] for r in records if r["engine"] == "cuda_graph"),
             "reference_exact_requests_by_engine": {engine: sum(r["reference_exact_match"] for r in records if r["engine"] == engine) for engine in ENGINES},
             "all_measured_requests_have_zero_capture_time": True,
             "statuses": statuses}
    assert audit["records"] == 360 and audit["real_graph_rejections"] > 0
    write_json(BASE / "summary.json", {"audit": audit, "rows": output_rows})
    lines = ["# WFD 真实生成 CUDA Graph A/B（A800，2026-11-25）", "",
        "在原生真实 WFD 调度器上捕获核心 R 计算，保留真实 greedy 验证、拒绝和回滚；没有采用 exp5 的强制接受调度。"
        "仅支持 batch=1、Ouro、固定完整四循环、无 KV sharing/自适应退出。P、C 和调度控制仍为 eager。", "",
        "两个模型 × 两个深度 × 两个数据集（各原始前 5 题），固定输出 128 token、FP16、每题 3 次重复。"
        "每个模型/深度配置独占一张 A800，三个执行路径共用同一个已加载模型，按固定随机置换和轮换顺序交替测量。", "",
        "三条路径为原始 eager、graph adapter 的 eager 对照、CUDA Graph。后两者使用相同的静态 KV、Rope 表、"
        "逐行 varlen attention 和计算顺序，区别为直接执行或 graph replay；两者与原始 eager 的 KV/attention 组织并非完全相同。", "",
        f"共 {len(records)} 条请求、{audit['output_tokens']} 个输出 token；graph 与相同 adapter eager 的 {len(pairs)} 对请求完整 token 和接受/回滚计数全部一致。"
        f"graph 路径共实际拒绝 {audit['real_graph_rejections']} 次草稿，验证了回滚路径。每个数据集每引擎 15 条请求，† 表示至少一条未通过独立 HF 参考，不计完整结果组的严格速度排名。", "",
        "| 模型 | 深度 | 数据集 | 原始 eager tok/s | adapter eager tok/s | graph tok/s | graph 相对同 adapter eager | graph 相对原始 eager |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in output_rows:
        cells = [row["model"], str(row["draft_depth"]), row["dataset"]]
        for engine in ENGINES:
            item = row["engines"][engine]
            cells.append(f"{item['request_tokens_per_second']:.2f}" + (" †" if item["reference_exact_requests"] != item["requests"] else ""))
        cells += [f"{row['graph_vs_same_adapter_eager_speedup']:.2f}×", f"{row['graph_vs_original_eager_speedup']:.2f}×"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "每题先取三次耗时中位数，再按总输出 token / 中位耗时总和计算吞吐。"
        "所有测量请求的额外捕获时间均为 0。首次预热预捕获 15 个四深度子集的图，捕获成本单独保存在 summary.json 的 warmups 中；"
        "这里展示预热后的完整 engine 请求时间，包含 prefill、调度和输出，不是纯 decode 吞吐。", "",
        "静态 KV 跨请求复用，重写 prompt 前缀，长度参数屏蔽旧后缀；输出另行 clone，避免后续图重放覆盖仍在验证的草稿。"
        "当前图路径还使用了作者 graph adapter 的 KV 访问方式，故相对原始 eager 的变化包含这些工程调整；"
        "隔离 graph replay 收益应看“相对同 adapter eager”一列。与原始 eager 输出存在差异时，实际回滚工作量也可能变化。", "",
        "独立参考检查数：`" + json.dumps(audit["reference_exact_requests_by_engine"]) + "`（各引擎 120 请求）。"
        "完整差异仍保留，不将 FP16 路径差异解释为任务准确率。该实验没有测新 graph AR 基线，所列倍率是执行引擎之间的 A/B 倍率。", "",
        "代码入口为 bench/wfd_cuda_graph.py，标准 runner 配置为 configs/wfd_cuda_graph.json；"
        "原生调度器与上游 submodule 未改写。原始记录和图捕获成本在本机 results/wfd_cuda_graph_ab_20261125/ 各模型/深度的 requests.jsonl 与 status.json。"
        "历史四方法主比较保持原状，不以本次 batch=1 原型覆盖原报告。", ""]
    markdown = "\n".join(lines)
    (BASE / "report.md").write_text(markdown)
    update_section("graph", markdown + "\n" + REPRODUCTION)
    write_legacy_redirect("wfd_cuda_graph_summary.md", "graph")
    print(json.dumps({"records": audit["records"], "exact_graph_control_pairs": len(pairs),
        "reference_exact": audit["reference_exact_requests_by_engine"], "report": str(BASE / 'report.md')}), flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while not summarize():
        if not args.watch:
            raise SystemExit("A/B measurements still running")
        print("Waiting for four WFD graph A/B configurations", flush=True)
        time.sleep(30)
