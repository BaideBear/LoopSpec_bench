"""Link the preserved benchmark/report artifacts without merging incompatible timings."""
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parent
main='../../../benchmarks/shared_a800_mixed64_20261202/a800-report.html'
assert (ROOT/main).is_file()
latest=['20261204-huginn-middle12-b8','20261204-huginn-middle12-independent64','20261204-unary-specialization','20261204-ambiguity-spare','20261204-window-cadence-cpu','20261204-huginn-independent-high','20261204-unit-readout','20261204-steady-row-budget','20261204-positive-confidence','20261204-frozen64-ouro14-d1-historical','20261204-frozen64-ouro14-start','20261204-active-bands','20261204-lowdepth','20261204-r24-bands','20261204-r24-feedback','20261204-borrow-gates','20261204-local-quota','20261204-quiet-bands','20261204-quiet-execution','20261204-quiet-direct','20261204-quiet-windows',
        '20261204-memory-root-floor','20261204-feedback-memory']
reports=list(ROOT.glob('*/report.html'))
reports.sort(key=lambda p:(latest.index(p.parent.name) if p.parent.name in latest else len(latest),
                           p.parent.name))
rows=[]
for p in reports:
    folder=p.parent;readme=folder/'README.md'
    title=readme.read_text().splitlines()[0].lstrip('# ') if readme.exists() else folder.name
    links=[f'<a href="{escape(str(p.relative_to(ROOT)))}">HTML 与图表</a>']
    for filename,label in (('README.md','结论与限制'),('metrics.csv','CSV'),('audit.json','审计'),('backup.json','备份校验')):
        if (folder/filename).is_file():
            links.append(f'<a href="{escape(str((folder/filename).relative_to(ROOT)))}">{label}</a>')
    rows.append(f'<tr><td>{escape(title)}</td><td>{" · ".join(links)}</td></tr>')
other=[]
for name in ('report_20261203.html','report_20261204.html'):
    if (ROOT/name).is_file():other.append(f'<li><a href="{name}">{name}</a></li>')
(ROOT/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LoopSpec / Forest 实验索引</title>
<style>body{font:16px system-ui;max-width:1180px;margin:32px auto;padding:0 20px;color:#1f2937;line-height:1.6}a{color:#1755b0}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #ddd}td:first-child{width:48%}.note{background:#eef4fb;padding:16px;border-radius:8px}</style>
<h1>统一基线与 Forest 研究实验</h1><p class="note">正式基线矩阵已完成。新N16/N12/N3候选的Huginn d8历史64次已完成，704臂匹配AR，七档观察领先；B16仅0.45%，不保证稳定优势。独立d8与历史d4继续运行；全模型全档位SOTA目标仍未完成。
开发报告中的速度在各报告的同卡、同输入对照内比较，保留失败和负结果。</p>
<h2>正式基线与早期批大小曲线</h2><ul><li><a href="'''+main+'''">正式 A800 报告：84 档、756 个基线成绩、Batch Size 曲线</a></li>'''
    +''.join(other)+'''</ul><h2>后续分项实验</h2><p>最近的执行层控制置顶。每份报告链接原始收据、图表与证据校验；执行层改进不自动等于算法领先。</p>
<table><tr><th>实验</th><th>保存的材料</th></tr>'''+''.join(rows)+'''</table>
<p><a href="../README.md">完整研究记录与冻结输入要求</a> · <a href="../Loop_Global_Speculation_Forest.md">原始 Forest 思路</a> ·
<a href="../Loop_Depth_Breadth_Forest_Research.md">Depth–Breadth 思路</a></p></html>''')
print(f'Indexed {len(reports)} detailed HTML reports and {len(other)} earlier overview pages')
