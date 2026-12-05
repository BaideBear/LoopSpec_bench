"""Render only audited completed slots; never fill unmeasured batch points."""
import base64
from collections import defaultdict
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BATCHES = (1, 2, 4, 8, 16, 32, 64)
QUOTAS = dict(zip(BATCHES, (10, 10, 10, 10, 9, 9, 6), strict=True))
BASELINES = ("wavefront", "loopspec", "loopspec_dual", "copyloop",
             "loopcache1", "loopcache2", "loopcache3", "loopfill", "packloop")
METHODS = ("ar", *BASELINES, "forest_full", "forest")


def main():
    audit = json.loads((HERE / "partial-audit.json").read_text())
    assert audit["original_baseline_and_input_hashes_verified"]
    records = list(csv.DictReader((HERE / "partial-metrics.csv").open()))
    overlap_path = HERE.parent / "20261205-mfh-native-load-probe/co-run-disclosure.json"
    overlap = json.loads(overlap_path.read_text()) if overlap_path.exists() else None
    affected = ({(int(row["cell"].removeprefix("independent-b")), row["slot"])
                 for row in overlap["potentially_overlapping_arms"]} if overlap else set())
    grouped = defaultdict(list)
    for row in records:
        grouped[int(row["batch"]), row["method"]].append(row)

    def metric(batch, method):
        rows = grouped[batch, method]
        if not rows:
            return None
        if any(row["matched_to_ar"] != "True" for row in rows):
            return None
        return sum(int(r["output_tokens"]) for r in rows) / sum(float(r["seconds"]) for r in rows)

    summaries = []
    for batch in BATCHES:
        n = audit["counts_by_batch"][str(batch)]
        if not n:
            continue
        rates = {name: metric(batch, name) for name in METHODS}
        assert all(len(grouped[batch, method]) == n for method in METHODS)
        refs = {name: rates[name] for name in BASELINES if rates[name] is not None}
        strongest = max(refs, key=refs.get) if refs else None
        comparisons = {}
        for reference in ("forest_full", strongest):
            if reference is None or rates["forest"] is None or rates[reference] is None:
                continue
            by_slot = {int(r["slot"]): r for r in grouped[batch, reference]}
            ratios = [float(by_slot[int(r["slot"])]["seconds"]) / float(r["seconds"])
                      for r in grouped[batch, "forest"]]
            comparisons[reference] = dict(
                ratio=rates["forest"] / rates[reference],
                paired_ratios=ratios, faster_slots=sum(r > 1 for r in ratios),
                compared_slots=len(ratios))
        work = {}
        for name in ("forest_full", "forest"):
            work[name] = {
                key: sum(float(r[key]) for r in grouped[batch, name])
                for key in ("actual_loop_rows", "core_forwards", "coda_rows",
                            "loop_steps", "decoded_tokens", "execution_selection_seconds")
            }
        summaries.append(dict(batch=batch, completed_groups=n, planned_groups=QUOTAS[batch],
                              complete=n == QUOTAS[batch], tokens_per_second=rates,
                              strongest_original_reference=strongest,
                              comparisons=comparisons, work=work,
                              potentially_concurrent_host_work_slots=sorted(
                                  slot for b, slot in affected if b == batch)))
    result = dict(source=audit["source"], gpu_uuid=audit["gpu_uuid"],
                  verified_completed_groups=audit["verified_completed_groups"], planned_groups=64,
                  panel_complete=audit["panel_complete"], goal_complete=False,
                  aggregation="sum(output_tokens)/sum(inclusive_batch_seconds)",
                  scope="audited completed slots only; incomplete tiers are provisional",
                  coda_attribution=dict(forest_shared_coda=True, full_control_shared_coda=True,
                      shared_vs_separate_effect_isolated=False,
                      overall_baseline_speedup_is_composite=True),
                  concurrent_host_work_disclosure=overlap,
                  batches=summaries)
    (HERE / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    available = [r["batch"] for r in summaries]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    colors = plt.get_cmap("tab20")
    for index, method in enumerate(METHODS):
        xs, rates, speedups = [], [], []
        for batch in available:
            value, ar = metric(batch, method), metric(batch, "ar")
            if value is not None and ar is not None:
                xs.append(batch)
                rates.append(value)
                speedups.append(value / ar)
        if xs:
            heavy = method in ("ar", "forest", "forest_full")
            label = {"forest": "forest [shared coda + budget]",
                     "forest_full": "full [shared coda]"}.get(method, method)
            for ax, ys in zip(axes, (rates, speedups), strict=True):
                ax.plot(xs, ys, marker="D" if method == "forest" else
                        "s" if method == "forest_full" else "o",
                        color=colors(index), linewidth=2.2 if heavy else 1,
                        alpha=1 if heavy else .7, label=label)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.set_xlim(.8, 80)
        ax.set_xlabel("Batch size (missing tiers remain blank)")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Output tokens/s, inclusive batch time")
    axes[1].set_ylabel("Throughput / same-run SGLang AR")
    axes[1].axhline(1, color="grey", linestyle=":", linewidth=1)
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Huginn d8 independent fixed64: {audit['verified_completed_groups']}/64 audited groups"
                 + (" (panel complete)" if audit["panel_complete"] else " (PARTIAL)"))
    fig.savefig(HERE / "batch-progress.png", dpi=150)
    plt.close(fig)

    def img(name):
        encoded = base64.b64encode((HERE / name).read_bytes()).decode()
        return f'<img alt="Audited batch progress" src="data:image/png;base64,{encoded}">'

    def fmt(number):
        return "输出不一致，暂停速度结论" if number is None else f"{number:.3f}"

    parts = [
        '<!doctype html><html lang="zh"><meta charset="utf-8">',
        "<title>Huginn protected64 实验进度与已审计结果</title>",
        "<style>body{font:16px/1.65 system-ui;max-width:1240px;margin:30px auto;padding:0 20px;"
        "color:#172535}table{border-collapse:collapse;width:100%;margin:18px 0}"
        "th,td{border:1px solid #ced9e2;padding:7px;text-align:right}"
        "th:first-child,td:first-child{text-align:left}img{width:100%}"
        ".notice{background:#fff3cd;padding:15px}code{overflow-wrap:anywhere}</style>",
        "<h1>Huginn protected64：统一 AR 与固定64批推理</h1>",
        f'<p class="notice">已审计 {audit["verified_completed_groups"]}/64 组。'
        + ("面板已完成。" if audit["panel_complete"] else "面板尚未完成；部分组不能代表完整 batch 档位。")
        + "目标仍未完成；一次计时不证明稳健 SOTA。</p>",
        "<p>同卡 GPU7，每臂每组计时一次，128 输出 token/request，warmup4 排除。"
        "AR 和原九个参考保持冻结输入与配置；forest_full 是相同生成、驻留和上下文的完整执行控制。"
        "forest 为冻结的新规则：活跃请求≥64时保护连续路径、软预算3，否则完整推进。"
        "所有吞吐均为输出总数除以包含选择开销的总墙钟；未测档位留空。</p>",
        "<p><strong>coda归因：</strong>forest与forest_full均启用shared coda，"
        "属于包含draft上下文改变的组合候选。二者之差不估计coda共享的独立贡献，"
        "对原基线的总体加速也不能全部归因于跨请求调度。"
        '<a href="../../paper_convergence_20261205/coda_prefix_contribution.md">'
        "coda前缀共享的单独结果与证据边界</a>。</p>",
        img("batch-progress.png"),
        "<h2>覆盖与正确性</h2><table><tr><th>Batch</th><th>已审计/计划</th><th>状态</th></tr>",
    ]
    if overlap:
        parts.insert(-1, '<p class="notice"><strong>并行主机工作披露：</strong>'
            "2026-12-05 北京时间21:46:34–21:48:56，GPU6执行一次MFH原生模型/图加载检查，"
            "可能与B2 slot0的部分臂重叠。GPU7算法、输入和计时不变；保留原结果，不重跑。"
            "共享主机资源的影响没有量化，B2 slot0整组标记为可能受影响。"
            '<a href="../20261205-mfh-native-load-probe/co-run-disclosure.json">'
            "时间区间、保守判定方法和逐臂清单</a>。</p>")
    for batch in BATCHES:
        n = audit["counts_by_batch"][str(batch)]
        status = "完成" if n == QUOTAS[batch] else ("部分结果" if n else "待执行/无完整收据")
        parts.append(f"<tr><td>{batch}</td><td>{n}/{QUOTAS[batch]}</td><td>{status}</td></tr>")
    parts.append("</table><p>已保存输出与共同AR的严格匹配："
                 f'{audit["matched_groups"]}/{audit["verified_completed_groups"]}组。'
                 "源码、冻结计划、原baseline配置和每请求输出见审计收据。"
                 "未完成臂的状态不能据此推断；失败保留原始阶段及信号，不填0×。</p>")
    if audit.get("observed_terminal_failures"):
        parts.append("<h2>原始失败信号</h2><pre>" + html.escape(json.dumps(
            audit["observed_terminal_failures"], indent=2, ensure_ascii=False)) + "</pre>")
    for summary in summaries:
        batch, rates = summary["batch"], summary["tokens_per_second"]
        strongest = summary["strongest_original_reference"]
        parts.append(f'<h2>B{batch}：{summary["completed_groups"]}/{summary["planned_groups"]}组</h2>'
                     "<table><tr><th>方法</th><th>token/s</th><th>相对共同AR</th></tr>")
        for method in sorted(METHODS, key=lambda k: -(rates[k] or 0)):
            speedup = rates[method] / rates["ar"] if rates[method] and rates["ar"] else None
            parts.append(f"<tr><td>{method}</td><td>{fmt(rates[method])}</td>"
                         f"<td>{fmt(speedup)}</td></tr>")
        parts.append("</table>")
        for name, comparison in summary["comparisons"].items():
            parts.append(f"<p>forest / {name} = {comparison['ratio']:.4f}；"
                         f"逐组较快 {comparison['faster_slots']}/{comparison['compared_slots']}。"
                         + ("这是原九个参考中本次观察的最强项。" if name == strongest else
                            "这是隔离新增剪枝贡献的控制。")
                         + "</p>")
        full, candidate = (summary["work"][name] for name in ("forest_full", "forest"))
        parts.append("<table><tr><th>累计工作/开销</th><th>forest_full</th><th>forest</th></tr>")
        for key in ("actual_loop_rows", "core_forwards", "coda_rows", "execution_selection_seconds"):
            parts.append(f"<tr><td>{key}</td><td>{full[key]:.3f}</td><td>{candidate[key]:.3f}</td></tr>")
        parts.append("</table>")
    parts.extend([
        "<h2>执行与校验版本</h2>",
        f'<p>GPU执行源码：<code>{html.escape(audit["source"])}</code>。'
        "原控制器的JSON/list汇总问题在推理结束后的校验边界触发；"
        "独立续跑控制器等待其自然退出、验证并复用完整结果，然后衔接剩余档位。"
        "原失败、日志和哈希保留；不修改GPU执行源码，不重复成功计时。</p>",
        '<p><a href="README.md">实验合同</a> · <a href="comparison.json">汇总数据</a> · '
        '<a href="partial-metrics.csv">逐组数据</a> · <a href="partial-audit.json">审计</a> · '
        '<a href="resume-queue.json">续跑部署收据</a></p></html>',
    ])
    (HERE / "report.html").write_text("\n".join(parts) + "\n")
    print(json.dumps(dict(groups=audit["verified_completed_groups"],
                          panel_complete=audit["panel_complete"],
                          report=str(HERE / "report.html"))))


if __name__ == "__main__":
    main()
