"""Rebuild the standalone bilingual-data / Chinese-narrative research report."""
import csv
import json
import re
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "docs/benchmarks/shared_a800_mixed64_20261202"
R = ROOT / "docs/research/global_speculation_forest"
E = R / "experiments"
H = E / "20261206-h800-fixed-main"
OUT = R / "paper_convergence_20261205/research-results-20261206.html"
TEMPLATE = Path(__file__).with_name("recurrent_research_report.template.html")
BASE = "https://github.com/BaideBear/LoopSpec_bench/blob/281aaeefb52975e77c2f50a8598de2b1b7a6dc88/"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def build():
    data = defaultdict(lambda: defaultdict(list))
    sources = []

    def source(label, path):
        assert path.is_file(), path
        sources.append(f'<li><a href="{BASE}{path.relative_to(ROOT)}">{escape(label)}</a></li>')

    def panel(m, d, w):
        return f"{m} · D{d} · {w}"

    def add(section, group, batch, method, rate=None, speed=None, note="", **extra):
        data[section][group].append(dict(b=int(batch), m=method,
            rate=float(rate) if rate is not None else None,
            speed=float(speed) if speed is not None else None, note=note, **extra))

    fixed = A / "fixed_batch_performance.csv"
    source("A800 固定批：756 行吞吐、同卡 AR 和成本近似", fixed)
    seen = set()
    for r in rows(fixed):
        p, b = panel(r["model"], r["draft"], r["workload"]), r["batch"]
        if (p, b) not in seen:
            add("a800", p, b, "ar", r["ar_tokens_per_second"], 1, gpu=r["gpu_uuid"])
            seen.add((p, b))
        add("a800", p, b, r["method"], r["method_tokens_per_second"], r["batch_speedup"],
            "调度成本：最近形状估计" if r["packloop_cost_approximation"] else "", gpu=r["gpu_uuid"])
    assert len(seen) == 84

    source("H800 固定批：逐方法成功数、失败信号、设备竞争和工作量", H / "audit.json")
    source("H800 矩阵终态（含复用面板）", H / "execution-completion.json")
    audit = read(H / "audit.json")
    for c in audit["cells"]:
        p = panel(c["model"], c["draft"], c["workload"])
        for m, v in c["methods"].items():
            notes = list(c["scheduling_caveats"]) if m == "packloop" else []
            if v["contention_risk"]:
                notes.append("外部并发风险")
            ok = v["tier_complete"]
            if not ok:
                f = v["capacity_precheck"] or v["failures"][0]
                notes.append(f'{v["completed_groups"]}/{v["expected_groups"]} 组；{f["signal"]}')
            add("h800", p, c["batch"], m, v["tokens_per_second"] if ok else None,
                v["speedup"] if ok else None, "；".join(notes), gpu=c["terminal_receipt"]["gpu_uuid"])
    reused = E / "20261205-huginn-h800-fixed64/comparison.json"
    source("H800 复用：Huginn D8 独立面板", reused)
    for c in read(reused)["batches"]:
        for m, rate in c["tokens_per_second"].items():
            if m in ("forest", "forest_full"):
                continue
            note = "外部并发风险；" if c["contention_risk"] else ""
            if m == "packloop":
                note += "调度成本沿用 A800→H800"
            add("h800", panel("huginn-3.5b", 8, "independent"), c["batch"], m, rate,
                rate / c["tokens_per_second"]["ar"], note.strip("；"),
                gpu=audit["reused_original_audit"]["gpu_uuids"][str(c["batch"])])
    top = A / "loopfill_node_ablation.csv"
    source("LoopFill Top-N：全部 120 个分支及原始容量信号", top)
    for r in rows(top):
        assert r["status"] == "ok"
        add("topn", f'{r["model"]} · {r["workload"]}', r["batch"],
            "ar" if r["arm"] == "ar" else "N=" + r["arm"], r["tokens_per_second"],
            r["speedup"], r["previous_signal"], gpu=r["gpu_uuid"], gamma=float(r["gamma"]), work=float(r["rows_per_decode_token"]))

    original = A / "a800-report.html"
    source("PackLoop：连续队列及四个逐调度对照的原始图表数据", original)
    source("PackLoop：逐档状态、共用 AR、最强对照", A / "packloop_bf16_status.csv")
    source("PackLoop：复刻边界、packed/split 正确性诊断", ROOT / "docs/packloop_reproduction.md")
    pack = json.loads(re.search(r'id="report-data">(.*?)</script>', original.read_text(), re.S)[1])["pack"]
    for r in pack:
        p = f'{r["model"]} · 上下文 {r["context"]}'
        if r["status"] != "ok":
            add("pack", p, r["batch"], "packloop", note=r["signal"] or r["failure_kind"] or r["status"], gpu=r["gpu_uuid"])
            continue
        assert len(r["schedules"]) == 6
        for m, v in r["schedules"].items():
            add("pack", p, r["batch"], m, v["rate"], v["rate"]/r["ar_tokens_per_second"],
                gpu=r["gpu_uuid"], rows=v["rows"], calls=v["forwards"])

    for d, w, name in [(8,"historical","middle12-b8"),(8,"independent","middle12-independent64"),
                       (4,"historical","middle12-d4-historical64"),(4,"independent","middle12-d4-independent64")]:
        path = E / f"20261204-huginn-{name}/metrics.csv"
        source(f"A800 原型：D{d} {w} 同轮全部方法", path)
        group = panel("huginn-3.5b", d, w)
        devices = {b: read(path.parent / f"b{b}-binding.json")["gpu_uuid"] for b in (1,2,4,8,16,32,64)}
        for r in rows(path):
            assert r["exact"] == "True"
            add("forest", group, r["batch"], r["method"], r["tokens_per_second"], r["speedup_vs_ar"], gpu=devices[int(r["batch"])])

    best = H / "available-depths.json"
    source("H800 跨深度参考（含 AR、仅完整成功档）", best)
    summary = []
    for c in read(best)["points"]:
        ref, proto = c["best_reference"], c["prototypes"]["forest_full"]
        summary.append(f'<tr><th>{c["batch"]}</th><td>{ref["method"]} / D{ref["draft"]}</td>'
                       f'<td>{ref["tokens_per_second"]:.2f}</td><td>{proto["tokens_per_second"]:.2f}</td>'
                       f'<td>{proto["observed_ratio_to_best_reference"]:.4f}×</td>'
                       f'<td>{ {2:"跨卡、并发风险",8:"并发风险"}.get(c["batch"],"同卡")}</td>'
                       f'<td title="{ref["gpu_uuid"]} / {proto["gpu_uuid"]}">{ref["gpu_uuid"][4:12]} / {proto["gpu_uuid"][4:12]}</td></tr>')
    for label, path in [
        ("固定批采样与计时协议", ROOT/"docs/paired64_a800.md"),
        ("H800：SGLang 运行范围与禁用项", H/"RUNTIME_SCOPE.md"),
        ("组合原型：54 臂归因", E/"20261205-huginn-attribution-controls/findings.md"),
        ("仅切换 shared coda 的配对结果", E/"20261205-huginn-coda-only-fixed64/comparison.json"),
        ("高并发硬预算：实际行与串行调用", E/"20261205-huginn-stage-budget/findings.md"),
        ("冻结保护剪枝：完整 64 组", E/"20261205-huginn-protected64-independent/partial-audit.json"),
        ("A800 无树链：完整 B64 六组与停止边界", E/"20261206-huginn-chain-high-a800/README.md"),
        ("研究回顾与其他负结果索引", OUT.parent/"experiment_retrospective_20261206.md"),
        ("A800 原始封包与缺失成本依赖说明", A/"evidence/README.md")]:
        source(label, path)
    assert [len(data[s]) for s in ("a800","h800","topn","pack","forest")] == [12,8,6,6,4]
    for section in data.values():
        for group in section.values():
            assert len(group) == len({(r["b"],r["m"]) for r in group})
            assert all(r["gpu"] for r in group if r["rate"] is not None)
    payload = json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False).replace("<","\\u003c")
    OUT.write_text(TEMPLATE.read_text().replace("@@DATA@@", payload).replace(
        "@@SOURCES@@", "".join(sources)).replace("@@BEST@@", "".join(summary)))


if __name__ == "__main__":
    build()
