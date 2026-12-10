"""Rebuild compact, audited development evidence; never join different GPUs/cohorts."""
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
GROUPS = {
    '20261204-huginn-depth-bands': ('Huginn: original four development prompts, GPU6', '*.json.gz', 42),
    '20261204-diverse-inputs': ('Huginn: sixteen diverse development prompts, GPU6', '*.json.gz', 15),
    '20261204-ouro-middle': ('Ouro B2/B4 supplement, old cluster', '*.json.gz', 24),
    '20261203-diverse-old': ('Sixteen diverse prompts, old cluster, two separate models', '*.json.gz', 8),
    '20261204-winner-feedback': ('Huginn B64: deeper winner feedback, GPU7', 'raw/002.json.gz', 7),
}


def records(path):
    receipt = read_json(path)
    result = []
    for row in audit(path):
        result.append(dict(model=receipt['model'], baseline_draft=receipt['baseline_draft_depth'],
            input_sha256=receipt['inputs_sha256'], code_commit=receipt['code_commit'],
            receipt=str(path.relative_to(ROOT)), **row))
    return result


def write_csv(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def curve(directory, rows, title):
    assert len({(r['model'], r['baseline_draft'], r['input_sha256'], r['gpu_uuid']) for r in rows}) == 1
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for arm in dict.fromkeys(r['arm'] for r in rows):
        if arm == 'ar': continue
        values = sorted((r for r in rows if r['arm'] == arm), key=lambda r: r['batch'])
        for ax, metric in zip(axes, ('speedup', 'rows_per_decode_token')):
            ax.plot([r['batch'] for r in values], [r[metric] for r in values], marker='o', label=arm)
    ticks = sorted({r['batch'] for r in rows})
    for ax in axes:
        ax.set_xscale('log', base=2); ax.set_xticks(ticks, [str(b) for b in ticks])
        ax.grid(alpha=.2); ax.set_xlabel('Batch size (observed points only)')
    axes[0].set_ylabel('Throughput / shared same-card AR'); axes[0].axhline(1, color='gray', ls='--')
    axes[1].set_ylabel('Executed loop rows / decoded token'); axes[1].axhline(32, color='gray', ls='--')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=8)
    fig.suptitle(title + '\n128 tokens/request; once per arm; development only, not mixed64', fontsize=11)
    fig.savefig(directory/'batch-speedup.png', dpi=140); plt.close(fig)


all_rows = []
for name, (title, pattern, count) in GROUPS.items():
    directory = ROOT/name
    rows = [r for path in sorted(directory.glob(pattern)) for r in records(path)]
    assert len(rows) == count
    if name == '20261204-winner-feedback':
        # Separate draft=4 baseline experiment: do not rank its ratios against
        # the draft=8 experiment's shared AR as if they were one measurement.
        rows += records(directory/'raw/strong-depth4.json.gz')
        smoke = [r for n in ('000','001') for r in audit(directory/f'raw/{n}.json.gz')]
        assert len(smoke) == 6
        proof = read_json(directory/'raw/001.json.gz')['resident_worker']
        assert proof['reused_model_and_arena']
        (directory/'resident-reuse-proof.json').write_text(json.dumps(dict(
            status='verified', short_validation_arms=6, timed_development_arms=len(rows),
            second_job=proof, scope='B4 to B2, same actual executor; no synthetic kernels'), indent=2)+'\n')
    write_csv(directory/'metrics.csv', rows)
    raw = sorted(directory.rglob('*.json.gz'))
    (directory/'audit.json').write_text(json.dumps(dict(status='verified',
        timed_development_arms=len(rows), all_outputs_match_shared_ar=True,
        scope='Development measurements only; no frozen mixed64 verdict',
        sources={str(p.relative_to(directory)): sha256_file(p) for p in raw}), indent=2)+'\n')
    if name in ('20261204-huginn-depth-bands', '20261204-diverse-inputs'):
        curve(directory, rows, title)
    all_rows.extend(rows)

assert len(all_rows) == 100
write_csv(ROOT/'metrics_20261204.csv', all_rows)
winner = [r for r in all_rows if r['receipt'].endswith('raw/002.json.gz')]
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
for ax, metric, label in zip(axes, ('tokens_per_second', 'rows_per_decode_token'),
                           ('Output tokens / second', 'Executed loop rows / decoded token')):
    ax.bar([r['arm'] for r in winner], [r[metric] for r in winner])
    ax.tick_params(axis='x', labelrotation=55, labelsize=8); ax.set_ylabel(label); ax.grid(axis='y', alpha=.2)
fig.suptitle('Huginn B64 winner feedback: less executed work did not improve throughput\nGPU7; diverse16 inputs; development only')
fig.savefig(ROOT/'20261204-winner-feedback/throughput-work.png', dpi=140); plt.close(fig)

table = ''.join('<tr>' + ''.join('<td>'+html.escape(str(v))+'</td>' for v in (
    r['model'], r['baseline_draft'], r['batch'], r['arm'], f"{r['speedup']:.3f}",
    f"{r['tokens_per_second']:.1f}", f"{r['rows_per_decode_token']:.3f}", r['receipt'])) + '</tr>' for r in all_rows)
page = '''<!doctype html><meta charset="utf-8"><title>Forest 开发实验补充</title>
<style>body{font:15px system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#1f2937}
img{max-width:100%}table{border-collapse:collapse;font-size:12px;width:100%}td,th{padding:6px;border-bottom:1px solid #ddd;text-align:left}
th{position:sticky;top:0;background:#f3f4f6}.table{overflow:auto}a{color:#0369a1}</style>
<h1>Forest 开发实验补充 · 2026-12-04</h1>
<p>本页新增归档 100 个开发测速臂，全部匹配同卡共享 AR。另有 6 个常驻模型复用短验证臂。
不是正式 mixed64 验收，不能宣称 SOTA。不同 GPU、输入集和 draft 的结果分开解读；每臂只计时一次。</p>
<p>主要发现：深层反馈在 Huginn 中等 batch 有收益，但 B64 仍落后 WFD8；winner-only 虽减少计算行，吞吐进一步下降。
旧集群在约 00:30 开始拒绝连接，其到期后新增、未取回的 winner 任务不计入结果。到期前的主结果与迁移备份已保存。</p>
<p><a href="../../../benchmarks/shared_a800_mixed64_20261202/a800-report.html">原始主实验完整报告</a> ·
<a href="../README.md">研究记录</a> · <a href="metrics_20261204.csv">本页可下载数据</a></p>
<h2>Huginn 原四条开发输入：七档 batch</h2><p>B2/B4 来自同一 CUDA 进程中的顺序任务，仍逐任务重载模型。
其他档来自独立任务；全部为新集群同一 GPU6、同输入来源、同模型后端。此差异随原始收据保留。</p>
<img src="20261204-huginn-depth-bands/batch-speedup.png">
<h2>Huginn 十六条多样输入：独立面板</h2><p>不与上图拼接；这些输入已经用于探索，不再称作未见留出集。</p>
<img src="20261204-diverse-inputs/batch-speedup.png">
<h2>B64 深层改判：节省行数未带来速度收益</h2><img src="20261204-winner-feedback/throughput-work.png">
<h2>原始收据对应的结果</h2><p>各行加速比仅相对于该 receipt 内的 AR；不把不同 receipt 当作同轮配对。</p>
<div class="table"><table><thead><tr><th>Model</th><th>Draft</th><th>Batch</th><th>Arm</th><th>× AR</th><th>token/s</th><th>Rows/token</th><th>Receipt</th></tr></thead><tbody>'''
(ROOT/'report_20261204.html').write_text(page + table + '</tbody></table></div>\n')
print('Verified 100 development arms and six resident reuse smoke arms')
