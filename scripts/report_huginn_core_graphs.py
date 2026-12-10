"""Render every archived graph screening result, including explicit CUDA OOM."""
import base64
from hashlib import sha256
import html
import json
from pathlib import Path
import tarfile

from bench.common import ROOT, write_json
from scripts.a800_failure import memory_failure

STUDY = ROOT / "docs/research/global_speculation_forest/experiments/20261206-huginn-core-segment-graphs"


def main():
    rows = []
    for archive in sorted(STUDY.glob("*.tar.gz")):
        with tarfile.open(archive) as tar:
            files = {m.name: tar.extractfile(m).read() for m in tar.getmembers()
                     if m.isfile() and (m.name.endswith(".json") or m.name.endswith(".log"))}
        for name, raw in files.items():
            if not name.endswith("/input.json"):
                continue
            setup = json.loads(raw)
            if not setup.get("timed_speed_measurements"):
                continue
            prefix = name.removesuffix("input.json")
            case = Path(prefix).name
            screen_name = prefix + "speed-screen.json"
            screen = json.loads(files[screen_name]) if screen_name in files else None
            snapshots = screen["snapshots"] if screen else {
                method:json.loads(files[prefix+f"speed-{method}.json"])
                for method in ("metadata", "graph", "ar") if prefix+f"speed-{method}.json" in files}
            rates = {method:packet["timing"]["output_tokens"]/packet["timing"]["batch_seconds"]
                     for method,packet in snapshots.items()}
            failures = [signal for path, body in files.items()
                        if path.endswith(".log") and case in Path(path).name
                        for line in body.decode(errors="replace").splitlines()
                        if (signal := memory_failure(line))]
            if failures:
                log_text="\n".join(body.decode(errors="replace") for path,body in files.items()
                                   if path.endswith(".log") and case in Path(path).name)
                if "graph" in snapshots and "ar" not in snapshots:
                    failure_stage = "ar_prefill" if "self.pre_executor" in log_text else "ar_measurement"
                else:
                    failure_stage = "graph_capture" if "entry = factory(" in log_text else "graph_measurement"
            else:
                failure_stage = None
            qualification = json.loads(files[prefix+"qualification.json"]) if prefix+"qualification.json" in files else None
            rows.append(dict(case=case, hardware="H800" if case.startswith("h800-") else "A800",
                batch=len(setup["samples"]), source=setup["source"],
                graph_span=setup.get("graph_span","segment"), graph_entries=setup.get("graph_entries",16),
                inclusive_tokens_per_second=rates,
                complete=screen is not None, failure=failures[-1] if failures else None,
                failure_stage=failure_stage,
                tokens_match_AR=all(value is None for value in screen["first_shared_ar_difference"].values())
                    if screen else None,
                first_segment_tensor_exact=all(c["exact"] for values in qualification["tensor_comparisons"].values()
                                                for c in values) if qualification else None,
                graph_vs_metadata=rates["graph"]/rates["metadata"] if "graph" in rates else None,
                graph_matches_metadata=(snapshots["graph"]["sequences"] == snapshots["metadata"]["sequences"])
                    if "graph" in snapshots and "metadata" in snapshots else None,
                graph_work=snapshots.get("graph",{}).get("graph_work"),
                archive=archive.name, archive_sha256=sha256(archive.read_bytes()).hexdigest()))
    rows.sort(key=lambda row:(row["hardware"],row["batch"],row["case"]))
    write_json(STUDY/"screen-summary.json", dict(cases=rows,
        formal64=False, comparisons="same-case paired arms only",
        timings_per_arm_group=1, missing_arm_rates_are_absent=True,
        incomplete_screens_are_not_plotted_as_zero=True,
        all_successful_graph_outputs_match_AR=all(row["tokens_match_AR"] for row in rows if row["complete"])))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12,5.5),layout="constrained")
    for i,row in enumerate(rows):
        ratio=row["graph_vs_metadata"]
        if ratio is not None and row["complete"]:
            ax.barh(i,ratio,color="#207a95" if row["hardware"]=="A800" else "#bb7441")
            ax.text(ratio+.01,i,f"{ratio:.3f}×",va="center")
        else:
            message=(row["failure"]["kind"]+" @ "+row["failure_stage"]) if row["failure"] else "incomplete"
            ax.text(.02,i,message,va="center",color="#ae2730")
    ax.axvline(1,color="#555",linestyle="--")
    ax.set_yticks(range(len(rows)),labels=[row["case"] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Graph / matched metadata throughput — one original group")
    ax.set_xlim(0,max(1.2,max((row["graph_vs_metadata"] or 0) for row in rows)+.13))
    ax.set_title("Huginn execution screening: paired results, failed points have no bar")
    fig.savefig(STUDY/"screen-comparison.png",dpi=150)
    plt.close(fig)
    image=base64.b64encode((STUDY/"screen-comparison.png").read_bytes()).decode()
    parts=['<!doctype html><meta charset="utf-8"><title>Huginn core graph development</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1250px;margin:32px auto;padding:0 22px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}img{width:100%}pre{white-space:pre-wrap}.notice{background:#fff0d4;padding:14px}</style>',
        '<h1>Huginn无树执行原型：全部开发组与失败信号</h1>',
        '<p>每个配置只用原冻结64计划中的首组，每请求128输出、每臂一次。4token诊断/warmup排除，计时中新图捕获和fallback包含在inclusive墙钟中。本页不替代正式64批面板。</p>',
        '<p class="notice">首片段hidden/KV逐元素检查不等于对所有生命周期的普遍等价证明。不同版本、硬件和开发轮次的绝对速度不拼接比较；只解释同组graph/metadata配对。失败保留CUDA OOM，未完成AR时不发布完整AR加速比，也不填0×。当前没有据此成立的新SOTA或论文贡献。</p>',
        f'<img alt="Graph versus metadata paired screening" src="data:image/png;base64,{image}">',
        '<table><tr><th>配置</th><th>卡/B</th><th>metadata</th><th>graph</th><th>AR</th><th>graph/metadata</th><th>正确性/失败</th></tr>']
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"
    for row in rows:
        rates=row["inclusive_tokens_per_second"]
        note="匹配共同AR" if row["complete"] and row["tokens_match_AR"] else (
            row["failure"]["kind"]+" @ "+row["failure_stage"] if row["failure"] else "未完成")
        parts.append(f'<tr><td>{row["case"]}</td><td>{row["hardware"]}/B{row["batch"]}</td><td>{fmt(rates.get("metadata"))}</td><td>{fmt(rates.get("graph"))}</td><td>{fmt(rates.get("ar"))}</td><td>{fmt(row["graph_vs_metadata"])}</td><td>{note}</td></tr>')
    parts.append("</table><h2>原始信号与计数</h2><pre>"+html.escape(json.dumps(rows,indent=2,ensure_ascii=False))+"</pre>")
    parts.append('<p><a href="README.md">实现与解释</a> · <a href="screen-summary.json">机器可读汇总</a> · <a href="../20261205-huginn-h800-fixed64/report.html">H800正式64批</a></p>')
    (STUDY/"report.html").write_text("\n".join(parts)+"\n")
    print(json.dumps(dict(cases=len(rows),complete=sum(row["complete"] for row in rows),
                          failures=sum(row["failure"] is not None for row in rows))))


if __name__ == "__main__":
    main()
