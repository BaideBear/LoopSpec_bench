"""Render the paper decision and provenance documents; never run benchmarks."""
import base64
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

import markdown

HERE = Path(__file__).resolve().parent


def main():
    names = ("README.md", "tree_free_pivot_20261206.md", "hpdc_huginn_plan.md", "coda_prefix_contribution.md", "paper_plan.md",
             "primary_work_audit.md", "history_and_claims.md")
    sections = []
    inputs = []
    for name in names:
        raw = (HERE / name).read_bytes()
        inputs.append(dict(path=name, sha256=sha256(raw).hexdigest()))
        content = markdown.markdown(raw.decode(), extensions=["tables", "fenced_code"])
        sections.append(f'<section id="{escape(name)}">{content}</section>')
    body = "\n".join(sections)
    images = []

    def embed(match):
        relative = match.group(1)
        path = (HERE / relative).resolve()
        assert path.is_relative_to(HERE.parent)
        raw = path.read_bytes()
        images.append(dict(path=relative, sha256=sha256(raw).hexdigest()))
        return 'src="data:image/png;base64,' + base64.b64encode(raw).decode() + '"'

    body = re.sub(r'src="([^"]+\.png)"', embed, body)
    html = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>论文方向收敛与历史归档 · 2026-12-05</title>'
        '<style>body{font:16px/1.8 system-ui,-apple-system,sans-serif;color:#203046;'
        'max-width:1120px;margin:40px auto;padding:0 24px;background:#fcfcfd}'
        'h1,h2,h3{line-height:1.4;color:#102843}h2{margin-top:2em}'
        'section{border-bottom:2px solid #d5deea;padding-bottom:32px;margin-bottom:40px}'
        'table{border-collapse:collapse;display:block;overflow:auto;font-size:14px}'
        'th,td{border:1px solid #d5deea;padding:9px 12px;vertical-align:top}th{background:#edf3fa}'
        'img{max-width:100%;height:auto}code{overflow-wrap:anywhere;background:#eef2f7}'
        'a{color:#135db3}nav{position:sticky;top:0;background:#fcfcfdf2;padding:10px;'
        'border-bottom:1px solid #ddd;font-size:14px}pre{overflow:auto}</style></head><body>'
        '<nav><a href="#tree_free_pivot_20261206.md">脱离森林依赖的研究建议</a> · '
        '<a href="#hpdc_huginn_plan.md">HPDC与Huginn主线</a> · '
        '<a href="#coda_prefix_contribution.md">coda前缀共享单独归因</a> · '
        '<a href="#paper_plan.md">论文方案</a> · '
        '<a href="#primary_work_audit.md">原论文/代码核查</a> · '
        '<a href="#history_and_claims.md">历史与证据台账</a></nav>'
        + body + '</body></html>\n'
    )
    (HERE / "report.html").write_text(html)
    (HERE / "render_manifest.json").write_text(json.dumps(
        dict(inputs=inputs, embedded_images=images, html_sha256=sha256(html.encode()).hexdigest(),
             role="Authored plan plus existing evidence; no new benchmark measurement"),
        indent=2) + "\n")
    print(json.dumps(dict(sections=len(names), embedded_images=len(images),
                          html_bytes=len(html.encode()))))


if __name__ == "__main__":
    main()
