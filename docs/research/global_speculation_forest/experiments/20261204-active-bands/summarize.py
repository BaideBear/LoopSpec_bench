"""Audit live active-count controls without combining fastest configurations."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
paths = [ROOT / f'{i:03}.json.gz' for i in range(5)]
assert len(audit(paths[0])) == 9
packets = [read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets] == [64, 4, 2, 1]
for key in ('model', 'code_commit', 'gpu_uuid', 'inputs_sha256', 'tokens'):
    assert len({p[key] for p in packets}) == 1
assert all(p['tokens'] == 128 for p in packets)
assert all(p['input_ids'] == packets[0]['input_ids'][:p['batch']] for p in packets)
assert all(p['resident_worker']['physical_arena'] == packets[0]['resident_worker']['physical_arena'] for p in packets)
rows, ranking, traces = [], {}, {}
for p, path in zip(packets, paths[1:]):
    arms = p['arms']
    best = max(('wavefront_quiet_metadata', 'copyloop_cycle_metadata', 'loopfill16_quiet_metadata'),
               key=lambda n: arms[n]['tokens_per_second'])
    rate = arms[best]['tokens_per_second']
    ranking[p['batch']] = dict(best_measured_control=best, tokens_per_second=rate)
    for row in audit(path):
        row['relative_to_best_measured_control'] = row['tokens_per_second'] / rate
        row['same_execution_ar_speedup'] = row['tokens_per_second'] / arms['ar_quiet_metadata']['tokens_per_second']
        row['decode_coda_rows'] = arms[row['arm']]['physical_readout']['coda_rows']
        rows.append(row)
    traces[p['batch']] = {a: v['timing']['forest']['load_control'] for a, v in arms.items() if 'forest' in v['timing']}
with (ROOT / 'metrics.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
(ROOT / 'audit.json').write_text(json.dumps(dict(status='verified', timed_development_arms=36,
    short_validation_arms=9, all_outputs_match_shared_ar=True, same_physical_arena=True,
    ranking=ranking, sources={p.name: sha256_file(p) for p in paths},
    scope='Online active-count budget/branching controls; not formal mixed64'), indent=2) + '\n')
(ROOT / 'transitions.json').write_text(json.dumps(traces, indent=2) + '\n')
labels = {'wavefront_quiet_metadata': 'WaveFront', 'copyloop_cycle_metadata': 'CopyLoop',
          'loopfill16_quiet_metadata': 'LoopFill N16', 'load_joint16_quiet_metadata': 'Old global',
          'load_joint16local_quiet_metadata': 'Old local', 'load_bands16_quiet_metadata': 'Bands global',
          'load_bands16local_quiet_metadata': 'Bands local'}
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
for ax, field, title in zip(axes.flat,
    ('tokens_per_second', 'relative_to_best_measured_control', 'recurrent_forwards', 'rows_per_decode_token'),
    ('Output tokens / second', 'Relative to strongest of three controls', 'Actual core forwards', 'Actual rows / decoded token')):
    for name, label in labels.items():
        ax.plot((1, 2, 4, 64), [next(r[field] for r in rows if r['batch'] == b and r['arm'] == name)
                               for b in (1, 2, 4, 64)], 'o-', label=label)
    ax.set_xscale('log', base=2)
    ax.set_xticks((1, 2, 4, 64), ('1', '2', '4', '64'))
    ax.set_xlabel('Batch size')
    ax.set_title(title)
    ax.grid(alpha=.2)
    if field == 'relative_to_best_measured_control': ax.axhline(1, color='black', ls='--', lw=1)
axes[0, 0].legend(fontsize=8)
fig.suptitle('Huginn live active-count bands (one timing per arm)')
fig.savefig(ROOT / 'active-bands.png', dpi=140)
plt.close(fig)
(ROOT / 'README.md').write_text('''# 在线活跃数分档：尾部复制未带来B64收益

36个128-token测速臂、9个短验证臂全部匹配共享AR，无OOM。全轮使用同一GPU6、物理arena和模型。
A>4用每请求N3单分支；A=2–4用N16、Top-2、Q4；A=1用N16单分支、Q4。
同时保留全局置信度分配和相同总预算的等额分配对照。

B64全局在最后32个core步骤确实开启复制/Top-2，但总core仍为1240，吞吐500.16，旧全局498.98；
等额版core从1248降至1240，但吞吐从512.53降到499.53。不能将减少8个core直接等同于加速。
B4全局从53.55升至58.76、B2从28.74升至29.94，但仍低于LoopFill的61.83/31.19。
B1新全局27.13，低于CopyLoop29.50。新分档未解决所有batch领先的目标。

不同B使用Diverse16的不同输入前缀，B64重复16条四次；曲线不是孤立的batch因果效应。
只覆盖三个对手而非全部九个，单次测量且未进入固定mixed64。0.2%的变化不作稳健优势解释。

[图表](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [实际切换](transitions.json) · [服务器备份](backup.json)
''')
table = ''.join(f'<tr><td>{r["batch"]}</td><td>{r["arm"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_best_measured_control"]:.3f}</td></tr>' for r in sorted(rows, key=lambda r: r['batch']))
(ROOT / 'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Forest在线活跃数分档</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style><h1>动态预算与分支：低batch改善，大batch尾部无净收益</h1><p>36测速臂与9短验证臂全部匹配共享AR。B64复制开关确实触发，但全局core未减少；同预算等额版减少8次core，却没有提高吞吐。B2/B4仍落后LoopFill，B1仍落后CopyLoop。</p><img src="active-bands.png" alt="随Batch变化的吞吐、对照比例、core和实际计算行"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对本轮最强对照</th></tr>''' + table + '''</table><p>不同B采用不同输入前缀；B64为16输入各重复4次。全轮同卡同arena，每臂一次，有限对照不等于正式SOTA验收。</p><p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(ranking))
