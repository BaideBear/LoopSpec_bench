"""Publish the small audited A800 summary; keep raw requests and assets ignored."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.common import UPSTREAM, git_revision, read_json, write_json
from bench.a800_report import update_section
from bench.a800_comparison import publish_comparison


def main():
    source = ROOT / "results/a800_20261125/comparison_native"
    destination = ROOT / "docs/benchmarks/a800_20261125"
    audit = read_json(source / "audit.json")
    summary = read_json(source / "summary.json")
    rows = read_json(source / "analysis.json")["rows"]
    assert summary["execution_finished"] and audit["all_passed"]
    assert audit["executed_jobs"] == 32 and audit["measured_request_records"] == 2600
    assert len(rows) == 96 and Counter(r["status"] for r in rows) == audit["correctness_counts"]
    eligible = {method: {(r["model"], r["dataset"], r["draft_depth"], r["batch_size"]): r
                        for r in rows if r["method"] == method and r.get("eligible_for_ranking")}
                for method in ("loopspec", "copyloop")}
    paired = eligible["loopspec"].keys() & eligible["copyloop"].keys()
    assert paired and all(eligible["copyloop"][key]["request_tokens_per_second"] >
                          eligible["loopspec"][key]["request_tokens_per_second"] for key in paired)
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in ("comparison.csv", "audit.json", "throughput.png", "throughput.pdf", "own_ar_speedup.png", "own_ar_speedup.pdf"):
        data = (source / name).read_bytes()
        source_sha256 = hashlib.sha256(data).hexdigest()
        if name.endswith(".csv"):
            data = data.replace(b"\r\n", b"\n")
        artifacts[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                           "source_sha256": source_sha256}
        (destination / name).write_bytes(data)
    write_json(destination / "provenance.json", {
        "measurement_base_commit": "50418aa",
        "note": "Measurements used the A800 modifications documented in this commit, before merging T4 runner improvements. Raw requests remain local.",
        "source_directory": str(source.relative_to(ROOT)),
        "source_runs": summary["source_runs"], "native_matrix": read_json(ROOT / "configs/native_matrix.json"),
        "upstream_commits": {method: git_revision(path) for method, path in UPSTREAM.items()},
        "assets": read_json(ROOT / "configs/assets.json"), "artifacts": artifacts,
    })
    lines = ["# NVIDIA A800 四方法实验总结", "",
        "实验日期：2026-11-25。GPU 为 NVIDIA A800-SXM4-80GB，各配置使用单张 GPU，无多卡切分。"
        "本报告从本机已完成的 `results/a800_20261125/comparison_native/` 导出；小体积统计表、审计摘要和图表随 Git 保存，逐请求原始记录继续保留在本机。", "",
        "## 主要结论", "",
        "- 48 个计划配置全部结束：32 个支持配置执行完成，16 个受 LoopSpec/CopyLoop 原生 batch 限制，明确标记不支持。",
        "- 2600 条测量记录、640000 个输出 token 和 20 条独立参考请求已核查；模型及数据文件哈希、四套环境依赖检查通过。审计通过表示记录完整，不表示所有输出序列相同。",
        "- 64 个已测配置/数据集结果中，44 个通过严格序列校验，20 个存在差异并排除出有效排名。GSM8K 为 29 个通过、3 个差异；MATH-500 为 15 个通过、17 个差异。",
        "- GSM8K 中，LoopCache depth=1 的合格请求吞吐随 batch 1→2→4 增加：1.4B 为 114.11→217.92→411.88 token/s，2.6B 为 62.62→119.43→225.78 token/s。",
        f"- 在相同客户端计时层级、且两者均通过校验的 {len(paired)} 个模型/数据集/深度组合中，CopyLoop 请求吞吐均高于 LoopSpec。不能把该观察解释为跨框架纯算法收益。", "",
        "## 实验设置", "",
        "| 项目 | 设置 |", "| --- | --- |",
        "| 模型 | Ouro-1.4B、Ouro-2.6B；目标完整循环次数 4 |",
        "| 数据 | GSM8K test、MATH-500 test，固定版本发布顺序索引 0–4，各 5 题 |",
        "| 参数 | greedy、FP16、分别在第1次或第2次循环后采样草稿、batch 1/2/4 |",
        "| 输出与重复 | 每份固定 128 token，忽略 EOS；预热 1 次、测量 5 次 |",
        "| batch | 同一题目的多个独立副本，使用原生 batch，不代表混合题目负载 |",
        "| 后端 | WFD torch；LoopCache flash/method 1；LoopSpec/CopyLoop triton |",
        "| KV 池 | 服务端 AR 与投机均为 8192 个物理槽位，逻辑上下文 2048 |",
        "| 统计 | 每题取 5 次耗时中位数，再以总输出 token / 耗时总和计算吞吐 |",
        "| 区间 | 按原始题目 ID 配对 bootstrap 1000 次，重复与 batch 副本不是独立样本 |", "",
        "WFD/LoopCache 测进程内 engine 请求时间，LoopSpec/CopyLoop 测客户端完整 HTTP 请求时间。"
        "原生框架、kernel、CUDA graph 和接口开销均可能影响结果，两个计时层级分别解释。"
        "启动、JIT 和预热在测量外；顺序为先 AR 后投机，没有随机交替。独立 HF 四循环 greedy 参考只用于序列核验，不作性能分母。", "",
        "## 四方法请求吞吐", "",
        "单位为整个 batch 的总输出 token/s；括号内为同框架 AR 耗时中位数总和 / 投机耗时中位数总和。"
        "† 表示严格序列不一致，保留耗时但不计合格排名。LoopCache 没有合格同路径 AR，倍率留空。"]
    index = {(r["method"], r["model"], r["dataset"], r["draft_depth"], r["batch_size"]): r for r in rows}
    for dataset in ("gsm8k", "math500"):
        lines += ["", "### " + dataset, "",
            "| 模型 | 深度 | batch | WFD（engine） | LoopSpec（client） | CopyLoop（client） | LoopCache（engine） |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for model in ("ouro-1.4b", "ouro-2.6b"):
            for depth in (1, 2):
                for batch in (1, 2, 4):
                    cells = [model, str(depth), str(batch)]
                    for method in ("wfd", "loopspec", "copyloop", "loopcache"):
                        row = index[method, model, dataset, depth, batch]
                        if row["status"] == "unsupported":
                            cells.append("不支持")
                            continue
                        cell = f"{row['request_tokens_per_second']:.2f}"
                        if row.get("own_ar_speedup") is not None:
                            cell += f" ({row['own_ar_speedup']:.2f}×)"
                        cells.append(cell + (" †" if not row["eligible_for_ranking"] else ""))
                    lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 一致性与使用范围", "",
        "| 方法 | 完成配置 | 不支持配置 | 通过的数据集结果 | 序列差异结果 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for method in ("wfd", "loopspec", "copyloop", "loopcache"):
        counts = Counter(r["status"] for r in rows if r["method"] == method)
        lines.append(f"| {method} | {(counts['ok'] + counts['correctness_failed']) // 2} | {counts['unsupported'] // 2} | {counts['ok']} | {counts['correctness_failed']} |")
    lines += ["", "一个配置覆盖两个数据集。严格校验检查全部重复及 batch 内每份输出，与同方法 AR（若有）和独立参考比较。"
        "序列差异不等于数学答案错误，本实验未测全数据集准确率。已定位的 FP16 logits 近似平局案例来自额外的 WFD SDPA 对照，不能据此归因主比较的全部差异。", "",
        "## 与 T4 结果的关系", "",
        "[T4 报告](t4_benchmark_summary.md) 与本轮具有相同的模型规模、数据集、固定题目索引、输出预算、深度与 batch 轴；但运行配置不同：", "",
        "| 项目 | T4 历史测量 | A800 主比较 |", "| --- | --- | --- |",
        "| WFD attention | sdpa 参考路径 | 作者默认 torch 融合路径 |",
        "| LoopCache attention | math | flash |",
        "| 服务物理 KV（AR/投机） | 2048 / 4096 | 8192 / 8192 |",
        "| 服务端请求计时 | HTTP 区间，排除日志解析 | 外层完整请求区间；本轮未提取 decode 日志 |",
        "| 数据集结果通过/差异 | 44 / 20；差异均在 MATH-500 | 44 / 20；GSM8K 也有 3 项差异 |", "",
        "因此，本报告不提供“纯 A800/T4 硬件加速倍数”。即使总通过数相同，通过的具体配置也不同。"
        "T4 旧依赖快照位于 `configs/environments/t4/`，A800 快照位于 `configs/environments/`。"
        "T4 的旧请求记录没有 A800 新增的内嵌模型 manifest 字段；当前汇总不会把缺少该字段的记录与已验证模型身份的参考混用。", "",
        "## 审计、图表与复现", "",
        "- [逐配置 CSV（含 95% 区间）](benchmarks/a800_20261125/comparison.csv)",
        "- [审计摘要](benchmarks/a800_20261125/audit.json) 与 [配置/来源及发布文件哈希](benchmarks/a800_20261125/provenance.json)",
        "- [吞吐 PNG](benchmarks/a800_20261125/throughput.png) / [PDF](benchmarks/a800_20261125/throughput.pdf)",
        "- [同框架 AR 加速比 PNG](benchmarks/a800_20261125/own_ar_speedup.png) / [PDF](benchmarks/a800_20261125/own_ar_speedup.pdf)", "",
        "上游四个提交均与 T4 报告固定版本相同；模型/数据来源 revision 与模型 manifest 哈希见上述来源记录和审计。"
        "运行步骤见 [运行说明](running.md)。原始 JSONL、参考 token、详细差异和完整环境快照留在本机 `results/a800_20261125/`，不随本摘要提交。"
        "仅凭已发布摘要不能重新执行逐请求核验。主结果只读取 full_wfd_torch 的 WFD、full 的 LoopCache、full_servers_8192 的服务方法，"
        "不混入 SDPA 对照或早期失败运行。", "",
        "本文数值对应合并 T4 的恢复/报表改进之前已完成的 A800 实验。本次合并没有重跑或改写历史请求耗时；"
        "合并后的代码已在单独输出目录重建全部 96 行汇总，并核对状态、排名资格与吞吐/AR 倍率逐项保持一致。"
        "每个数据集仅 5 个固定样本，bootstrap 区间不能支持完整数据集或其他 GPU 上的一般性排名。", ""]
    update_section("baseline", "\n".join(lines))
    publish_comparison()
    print(json.dumps({"exported": str(destination.relative_to(ROOT)), "result_rows": len(rows), "correctness": audit["correctness_counts"]}))


if __name__ == "__main__":
    main()
