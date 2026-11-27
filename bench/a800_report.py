"""Update one audited experiment in the consolidated A800 report."""
import re

from bench.common import ROOT, project_path

REPORT = ROOT / "docs/a800_benchmark_summary.md"
SECTIONS = {
    "comparison": ("comparison", "四方法统一对比：TTFT、TPOT 与吞吐量"),
    "expanded": ("huginn-humaneval", "Huginn / HumanEval 实验与一致性审计（2026-11-26）"),
    "baseline": ("baseline-throughput", "历史四方法吞吐（2026-11-25）"),
    "graph": ("wfd-cuda-graph", "WFD 真实生成 CUDA Graph A/B（2026-11-25）"),
    "latency": ("latency", "Ouro TTFT / TPOT（2026-11-25）"),
    "counters": ("speculation-counters", "投机命中与验证失败统计（2026-11-26）"),
    "expanded_counters": ("speculation-counters-all", "三模型 / 三数据集投机命中统计（2026-11-26）"),
    "depth_probe": ("depth-maturity", "Huginn 深层前缀机制验证（2026-11-26）"),
    "native_ar_diagnosis": ("huginn-native-ar", "Huginn 同框架 AR / draft 正确性复核（2026-11-27）"),
    "ifm_moe_acceptance": ("ifm-moe-acceptance", "IFM MoE Huginn / LoopSpec 接收率（2026-11-27）"),
    "ifm_moe_suite": ("ifm-moe-suite", "四种 IFM loop MoE / 相同相对草稿深度接收率（2026-11-27）"),
    "deeper_draft": ("deeper-draft", "Dense / MoE 加深草稿的接收率（2026-11-27）"),
}
BASELINE_NOTE = (
    "本节是启用 WFD CUDA Graph 之前的历史吞吐矩阵：WFD 的 R 为 eager，"
    "表内 torch 指 attention 后端。LoopCache 的 flash 指 prefill attention，"
    "decode 使用原生索引 Triton 路径。后续图模式结果见 [WFD A/B](#wfd-cuda-graph)，"
    "不替换本节的历史耗时。"
)


def markers(section):
    if section not in SECTIONS:
        raise ValueError(f"Unknown A800 report section: {section}")
    return f"<!-- a800:{section}:start -->", f"<!-- a800:{section}:end -->"


def render_section(section, markdown):
    """Nest a standalone report while preserving fenced code verbatim."""
    anchor, title = SECTIONS[section]
    lines = markdown.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines.pop(0)
    nested, fence = [], None
    for line in lines:
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if match:
            delimiter = match[1]
            if fence is None:
                fence = delimiter
            elif delimiter[0] == fence[0] and len(delimiter) >= len(fence):
                fence = None
        if fence is None and re.match(r"^#{1,5} ", line):
            line = "#" + line
        nested.append(line)
    body = "\n".join(nested).strip()
    if section == "baseline":
        body = BASELINE_NOTE + "\n\n" + body
    return f'<a id="{anchor}"></a>\n\n## {title}\n\n{body}\n'


def update_section(section, markdown, report_path=REPORT):
    """Refuse missing/ambiguous boundaries instead of clobbering other results."""
    path = project_path(report_path)
    text = path.read_text()
    begin, end = markers(section)
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError(f"Expected exactly one marker pair for A800 section {section}")
    start = text.index(begin) + len(begin)
    stop = text.index(end)
    if stop < start:
        raise ValueError(f"Reversed A800 section markers: {section}")
    replacement = "\n\n" + render_section(section, markdown) + "\n"
    path.write_text(text[:start] + replacement + text[stop:])


def write_legacy_redirect(filename, section):
    anchor, title = SECTIONS[section]
    path = project_path(ROOT / "docs" / filename)
    path.write_text(
        f"# {title}\n\n"
        f"本报告已合并至 [A800 实验总结：{title}](a800_benchmark_summary.md#{anchor})。"
        "完整表格、统计口径、审计与复现入口统一在该文件维护。\n"
    )
