"""Compare complete H800 reference tiers without hiding pending depths or devices."""
from datetime import datetime, timezone
import html
import json
import math

from bench.common import write_json
from scripts.plan_forest_mixed64 import BASELINES
from scripts.report_h800_fixed_main import DIRECTORY, audit_new, reused_cells
from scripts.report_huginn_h800_fixed64 import audit as audit_previous, QUOTAS


REQUESTED_DRAFTS = (2, 4, 8)
PROTOTYPES = ("forest_full", "forest")


def execution_complete(cell):
    return (cell["terminal_published"] and cell["expected_groups"] > 0
            and cell["groups"] == cell["expected_groups"]
            and cell.get("execution_coverage", {}).get("measurements_complete") is True)


def eligible(cell, stats):
    quota = QUOTAS.get(cell["batch"])
    return (quota is not None and execution_complete(cell)
            and cell["groups"] == cell["expected_groups"] == quota
            and stats["tier_complete"]
            and stats["completed_groups"] == stats["matched_groups"] == quota
            and isinstance(stats["tokens_per_second"], (int, float))
            and math.isfinite(stats["tokens_per_second"]) and stats["tokens_per_second"] > 0)


def compare(cells):
    """Absolute throughput comparison; each point retains its own paired AR."""
    selected = [c for c in cells if c["model"] == "huginn-3.5b"
                and c["workload"] == "independent" and c["draft"] in REQUESTED_DRAFTS]
    points = []
    for batch in sorted(QUOTAS):
        tiers = [c for c in selected if c["batch"] == batch]
        candidates, prototypes, missing = [], {}, []
        for draft in REQUESTED_DRAFTS:
            matching = [c for c in tiers if c["draft"] == draft]
            if len(matching) > 1:
                raise ValueError("Duplicate independent model/draft/batch tier")
            if not matching:
                missing.append(draft)
        for cell in tiers:
            if not execution_complete(cell):
                if cell["draft"] not in missing:
                    missing.append(cell["draft"])
            for method, stats in cell["methods"].items():
                if not eligible(cell, stats):
                    continue
                point = dict(method=method, draft=cell["draft"], cell=cell["key"],
                    tokens_per_second=stats["tokens_per_second"],
                    paired_ar_speedup=stats["speedup"], gpu_uuid=cell["gpu_uuid"],
                    execution_source=cell["execution_source"],
                    contention_risk=bool(cell.get("contention_risk") or stats.get("contention_risk")),
                    scheduling_caveats=cell.get("scheduling_caveats", []))
                if method in ("ar", *BASELINES):
                    candidates.append(point)
                elif method in PROTOTYPES:
                    if method in prototypes:
                        raise ValueError("Multiple prototype tiers need an explicit selection policy")
                    prototypes[method] = dict(point, includes_shared_coda=True)
        if not candidates or "forest_full" not in prototypes:
            raise ValueError("Missing complete reference or prototype tier at B" + str(batch))
        candidates.sort(key=lambda p: (-p["tokens_per_second"], p["method"], p["draft"]))
        best = candidates[0]
        for prototype in prototypes.values():
            prototype["observed_ratio_to_best_reference"] = (
                prototype["tokens_per_second"] / best["tokens_per_second"])
            prototype["same_physical_gpu_as_best_reference"] = (
                prototype["gpu_uuid"] == best["gpu_uuid"])
        points.append(dict(batch=batch, expected_groups=QUOTAS[batch],
            pending_draft_labels=sorted(missing), best_reference=best,
            reference_candidates=candidates, prototypes=prototypes))
    return dict(kind="available-complete-h800-independent-tiers-v1",
        generated_at=datetime.now(timezone.utc).isoformat(),
        requested_draft_labels=list(REQUESTED_DRAFTS), points=points,
        all_requested_depth_panels_complete=all(not p["pending_draft_labels"] for p in points),
        includes_ar_as_reference=True, incomplete_method_tiers_eligible=False,
        verified_execution_terminal_required=True,
        draft_field_means_panel_label=True,
        loopfill_actual_configuration=dict(draft_depths=[4, 8], N=16, k=2, Q=4, c=.7, requery=True),
        aggregation="sum(output_tokens) / sum(batch_seconds); no averaging per-group ratios",
        comparison_scope="complete reproduced tiers only; independent workload; same H800 class",
        cross_device_or_cross_time_causal_claim=False, external_native_sota_claim=False,
        research_goal_complete=False, new_gpu_experiments_started=False)


def snapshot():
    current = audit_new(DIRECTORY)
    old, metrics = audit_previous()
    if current["frozen_plan_sha256"] != old["frozen_plan_sha256"]:
        raise ValueError("Cross-depth comparison changed frozen inputs")
    devices = {}
    for row in current["checked"]:
        devices.setdefault(row["key"], set()).add(row["gpu_uuid"])
    cells = current["cells"]
    for cell in cells:
        values = devices.get(cell["key"], set())
        if len(values) > 1:
            raise ValueError("A cell changed physical devices")
        cell.update(gpu_uuid=next(iter(values), None), execution_source=current["source"])
    old_devices = {int(batch): uuid for batch, uuid in old["gpu_uuids"].items()}
    previous = reused_cells(old, metrics)
    for cell in previous:
        cell.update(gpu_uuid=old_devices[cell["batch"]], execution_source=old["source"])
    result = compare(cells + previous)
    result.update(frozen_plan_sha256=current["frozen_plan_sha256"],
        new_audit_observed_at=current["observed_at"],
        verified_new_groups=current["verified_published_new_groups"],
        verified_reused_groups=old["groups"])
    return result


def render_plot(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = result["points"]
    positions = list(range(len(rows)))
    proto = [r["prototypes"]["forest_full"] for r in rows]
    reference = [r["best_reference"]["tokens_per_second"] for r in rows]
    ratios = [p["observed_ratio_to_best_reference"] - 1 for p in proto]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")
    axes[0].plot(positions, reference, "s-", color="#64748b", label="Strongest complete reference")
    axes[0].plot(positions, [p["tokens_per_second"] for p in proto], "o-",
                 color="#2563eb", label="Combined prototype (shared coda)")
    axes[0].set_ylabel("Output tokens / second")
    axes[0].set_title("Observed throughput")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].axhline(0, color="#64748b", linewidth=1)
    axes[1].plot(positions, ratios, "o-", color="#2563eb")
    axes[1].set_ylabel("Observed gain over available reference")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title("Available depths only; pending tiers excluded")
    risk_label_used = False
    for i, row in enumerate(rows):
        p = proto[i]
        axes[1].annotate(f"{100 * ratios[i]:.2f}%", (i, ratios[i]),
                         xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        if p["contention_risk"] or row["best_reference"]["contention_risk"]:
            axes[1].scatter([i], [ratios[i]], s=70, facecolors="white",
                            edgecolors="#ea580c", linewidths=2, zorder=4,
                            label=None if risk_label_used else "Historical contention risk")
            risk_label_used = True
    for axis in axes:
        axis.set_xticks(positions, [str(r["batch"]) for r in rows])
        axis.set_xlabel("Batch size")
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].margins(y=.3)
    if risk_label_used:
        axes[1].legend(fontsize=8, loc="lower right")
    pending = sorted({d for row in rows for d in row["pending_draft_labels"]})
    pending_text = "; ".join(
        "D" + str(d) + ": B" + "/".join(
            str(row["batch"]) for row in rows if d in row["pending_draft_labels"])
        for d in pending) or "none"
    present = "/".join(str(row["batch"]) for row in rows if not row["pending_draft_labels"])
    coverage = " | All depths present: B" + present if present else ""
    fig.suptitle("Huginn H800 fixed64 — provisional cross-depth comparison\n"
        + "Pending " + pending_text + coverage + " | Single timing; shared coda",
        fontsize=11)
    fig.savefig(DIRECTORY / "available-depths.svg", metadata={"Date": None})
    fig.savefig(DIRECTORY / "available-depths.png", dpi=160)
    plt.close(fig)
    svg = DIRECTORY / "available-depths.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


def render_note(result):
    lines = ["# 已完成深度的观测最优比较", "",
        f"核验时间：{result['generated_at']}。两侧均重新检查原始归档、冻结输入和同组 AR。",
        "这里只比较已经完整执行并匹配 AR 的方法档位，包含 AR 本身作为竞争参考。",
        "未完成、部分成功或容量拒绝的档位不会通过取成功子集进入最优选择。", "",
        "| B | 当前最佳参考 | 参考 token/s | 组合原型 token/s | 原型 / 参考 | 同一物理 GPU | 待完成深度 |",
        "|---|---|---:|---:|---:|---|---|"]
    table = []
    for row in result["points"]:
        ref, p = row["best_reference"], row["prototypes"]["forest_full"]
        risk = p["contention_risk"] or ref["contention_risk"]
        values = [str(row["batch"]) + (" *" if risk else ""),
            f"{ref['method']} / D{ref['draft']}", f"{ref['tokens_per_second']:.3f}",
            f"{p['tokens_per_second']:.3f}", f"{p['observed_ratio_to_best_reference']:.4f}×",
            "是" if p["same_physical_gpu_as_best_reference"] else "否",
            ", ".join(map(str, row["pending_draft_labels"])) or "无"]
        lines.append("| " + " | ".join(values) + " |")
        table.append("<tr>" + "".join("<td>" + html.escape(v) + "</td>" for v in values) + "</tr>")
    coverage = ("本图独立负载的 D2/D4/D8 七档面板均已完整归档并核验终态；失败方法仍不进入最优选择。"
                if result["all_requested_depth_panels_complete"] else
                "本图独立负载仍有深度档位待完成，逐档覆盖情况见表。")
    caveats = [
        coverage + "它不证明其他负载已完成，也不支持外部原生实现的全局 SOTA 结论。",
        "D2/D4/D8 指面板标签。LoopFill 在这些面板均固定草稿深度 (4,8)、N=16；不是把 LoopFill 改成草稿深度 2、4 或 8，也没有在此纳入新的 H800 N 消融。",
        "组合原型包含 shared coda，改变草稿运行轨迹，其收益不能全部归于置信度剪枝。原始输出在该冻结测试集上匹配同组 AR，不构成对所有输入的等价性证明。",
        "带 * 的 B2/B8 有旧运行外部并发风险。B2 新旧面板的最佳参考与原型接近持平，不能继续笼统宣称每个 batch 都领先 3%–9%。",
        "吞吐倍率比较各档原始总量吞吐；各自相对同组 AR 的倍率、设备 UUID、执行源和成本近似均保留在 JSON。跨设备、跨时间的差异不视为因果证明，没有额外重复计时或校准。",
        "PackLoop 的 A800→H800、存在时 D4→D2/B64→B32 成本近似，以及失败档位的限制仍见主报告。这份 CPU 分析没有增加任何 GPU 工作，固定主实验仍优先。",
    ]
    lines += ["", "![观测比较](available-depths.svg)", ""] + ["- " + text for text in caveats]
    lines += ["", "[结构化数据](available-depths.json) · [交互主报告](report.html)"]
    (DIRECTORY / "AVAILABLE_DEPTHS.md").write_text("\n".join(lines) + "\n")
    page = """<!doctype html><meta charset="utf-8"><title>Huginn H800 已完成深度比较</title>
<style>body{max-width:1160px;margin:28px auto;padding:0 18px;font:15px/1.6 system-ui;color:#17263d}
img{width:100%}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #dae1eb;padding:9px;text-align:left}
.note{background:#fff8e8;padding:16px;border-radius:8px}a{color:#2563eb}</style>
<h1>Huginn H800：已完成深度的观测比较</h1><p>完整档位才进入最优选择，AR 本身也作为竞争参考。</p>
<img src="available-depths.svg" alt="已完成深度的吞吐和原型增益比较">
<table><thead><tr><th>B</th><th>最佳参考</th><th>参考 token/s</th><th>原型 token/s</th><th>原型/参考</th><th>同卡</th><th>待完成深度</th></tr></thead><tbody>"""
    page += "".join(table) + "</tbody></table><div class=note><ul>"
    page += "".join("<li>" + html.escape(text) + "</li>" for text in caveats)
    page += "</ul></div><p><a href=available-depths.json>数据与设备来源</a> · <a href=report.html>交互主报告</a></p>"
    (DIRECTORY / "available-depths.html").write_text(page)


def main():
    result = snapshot()
    write_json(DIRECTORY / "available-depths.json", result)
    render_plot(result)
    render_note(result)
    print(json.dumps(dict(points=len(result["points"]),
        pending_depths=sorted({d for r in result["points"] for d in r["pending_draft_labels"]}),
        new_gpu_experiments_started=False, research_goal_complete=False)))


if __name__ == "__main__":
    main()
