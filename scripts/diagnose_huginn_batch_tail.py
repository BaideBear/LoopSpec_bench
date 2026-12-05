"""Offline batch-completion diagnostics from already audited latency receipts."""
import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import html
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

from bench.common import ROOT, read_json, write_json
from bench.recurrent.forest_evaluation import unseal

SOURCE = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-protected64-independent"
OUTPUT = ROOT / "docs/research/global_speculation_forest/experiments/20261205-huginn-batch-tail"
METHODS = ("ar", "forest_full", "forest")


def completion_proxies(arm):
    """Reported request durations are a proxy, not exact shared-clock finishes."""
    duration = arm["batch_seconds"]
    requests = arm["requests"]
    if not requests or not isfinite(duration) or duration <= 0:
        raise ValueError("Require a measured synchronous batch")
    latencies = sorted(row["request_seconds"] for row in requests)
    steps = [row["loop_steps"] for row in requests]
    if (any(not isfinite(x) or not 0 < x <= duration for x in latencies)
            or any(type(x) is not int or x <= 0 for x in steps)):
        raise ValueError("Invalid common-batch request duration or serial steps")
    p75 = latencies[ceil(.75 * len(latencies)) - 1]
    return dict(batch_seconds=duration,
        reported_latency_p75=p75,
        reported_mean_latency=mean(latencies),
        residual_after_p75_seconds=duration - p75,
        max_over_mean_serial_steps=max(steps) / mean(steps))


def aggregate(rows):
    seconds = sum(row["batch_seconds"] for row in rows)
    if not rows or seconds <= 0:
        raise ValueError("Cannot summarize absent batches")
    return dict(groups=len(rows), batch_seconds=seconds,
        residual_after_p75_share=sum(r["residual_after_p75_seconds"] for r in rows) / seconds,
        reported_mean_latency_over_batch=sum(r["reported_mean_latency"] for r in rows) / seconds,
        mean_max_over_mean_serial_steps=mean(r["max_over_mean_serial_steps"] for r in rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    audit = read_json(SOURCE / "partial-audit.json")
    inputs, rows = [], []
    grouped = defaultdict(list)
    counts = {int(k): value for k, value in audit["counts_by_batch"].items()}
    quota = {1: 10, 2: 10, 4: 10, 8: 10, 16: 9, 32: 9, 64: 6}
    for checked in audit["checked_slots"]:
        batch, slot = checked["batch"], checked["slot"]
        if batch == 1 or counts[batch] != quota[batch]:
            continue
        path = SOURCE / f"independent-b{batch}-slot-{slot:02d}.json.gz"
        checksum = sha256(path.read_bytes()).hexdigest()
        if not checked["matched"] or checksum != checked["sha256"]:
            raise ValueError("Use only previously verified complete-tier receipts")
        row = unseal(path)["row"]
        inputs.append(dict(path=str(path.relative_to(ROOT)), sha256=checksum))
        for method in METHODS:
            arm = row["arms"][method]
            if len(arm["requests"]) != batch or arm["output_tokens"] != batch * 128:
                raise ValueError("Changed synchronous batch or output budget")
            metrics = completion_proxies(arm)
            grouped[batch, method].append(metrics)
            rows.append(dict(batch=batch, slot=slot, method=method, **metrics))
    summaries = [dict(batch=batch, method=method, **aggregate(grouped[batch, method]))
                 for batch in sorted({key[0] for key in grouped}) for method in METHODS]
    result = dict(kind="huginn-offline-batch-tail-proxy-v1",
        source=audit["source"], audited_source_groups=audit["verified_completed_groups"],
        complete_tiers_only=True, new_inference_executions=0, speed_samples=0,
        exact_shared_clock_completion_trace=False, gpu_idle_time_measured=False,
        causal_counterfactual=False, performance_upper_bound_claimed=False,
        aggregation="sum(residual seconds)/sum(batch seconds); mean latency similarly time-weighted",
        input_receipts=inputs, summaries=summaries, per_group=rows,
        caveats=[
            "Request durations are measured from individual admission instants, not a common absolute start.",
            "All source requests use synchronous admission and the same 128-token output budget.",
            "Residual/mean-latency ratios describe these receipts; neither is GPU utilization or recoverable time.",
            "B2 slot0 has a disclosed possible overlap with a finite GPU6 graph setup.",
            "Offline final completion labels cannot be consulted by a runtime scheduler.",
        ])
    write_json(args.output / "diagnosis.json", result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for method, label in zip(METHODS, ("SGLang AR", "Full [shared coda]", "Budget [shared coda]"), strict=True):
        values = [s for s in summaries if s["method"] == method]
        xs = [s["batch"] for s in values]
        axes[0].plot(xs, [100*s["residual_after_p75_share"] for s in values], marker="o", label=label)
        axes[1].plot(xs, [100*s["reported_mean_latency_over_batch"] for s in values], marker="o", label=label)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks((2, 4, 8, 16, 32, 64), ("2", "4", "8", "16", "32", "64"))
        ax.set_xlabel("Batch size")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Residual after reported p75 completion (%)")
    axes[1].set_ylabel("Mean reported request duration / batch time (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Offline completion proxies, not GPU idle time or a speedup bound")
    fig.savefig(args.output / "tail-proxies.png", dpi=150)
    plt.close(fig)
    image = base64.b64encode((args.output / "tail-proxies.png").read_bytes()).decode()
    body = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>批完成时间诊断</title>',
        "<style>body{font:16px/1.7 system-ui;max-width:1180px;margin:30px auto;padding:0 20px}"
        "img{width:100%}td,th{padding:7px;border:1px solid #ccd6df}table{border-collapse:collapse;width:100%}</style>",
        "<h1>Huginn批完成时间：已有收据的离线诊断</h1>",
        "<p>没有新增GPU推理、成本校准或速度样本。仅消费已审计完整档位，"
        "检查请求完成是否严重分散，以判断下一轮是否值得优先研究批内尾部均衡。</p>",
        "<p>每请求时延从各自接纳时刻开始；同步接纳也不等于已经保存了精确共同时间线。"
        "图中残差与平均时延比例不是GPU利用率、空闲时间或可获得的加速上限。"
        "B2 slot0的并行主机工作标记仍保留。最终完成标签只能用于离线诊断。</p>",
        f'<img alt="完成时间分散代理" src="data:image/png;base64,{image}">',
        "<table><tr><th>Batch</th><th>Full残差/p75</th><th>Full平均时延/批耗时</th>"
        "<th>Full最长/平均串行loop步数</th></tr>"]
    for summary in summaries:
        if summary["method"] == "forest_full":
            body.append(f'<tr><td>{summary["batch"]}</td>'
                f'<td>{100*summary["residual_after_p75_share"]:.2f}%</td>'
                f'<td>{100*summary["reported_mean_latency_over_batch"]:.2f}%</td>'
                f'<td>{summary["mean_max_over_mean_serial_steps"]:.3f}</td></tr>')
    body.append("</table><p>完整输入hash、定义和逐组数据见"
                '<a href="diagnosis.json">diagnosis.json</a>。'
                "这些观察不构成重排或剪枝的因果速度结果；不据此投入新的阈值扫描。</p></html>")
    (args.output / "report.html").write_text("\n".join(body) + "\n")
    print(json.dumps(dict(source_groups=len(inputs), summaries=summaries, new_gpu_work=0)))


if __name__ == "__main__":
    main()
