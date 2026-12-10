"""Audit positive-floor GPU controls; retain neutral and negative results."""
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
paths = [ROOT/f'{i:03}.json.gz' for i in range(4)]
assert len(audit(paths[0])) == 8
packets = [read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets] == [64, 4, 1]
for key in ('code_commit', 'model', 'gpu_uuid', 'tokens', 'inputs_sha256'):
    assert len({p[key] for p in packets}) == 1
assert all(p['tokens']==128 for p in packets)
assert all(p['input_ids']==packets[0]['input_ids'][:p['batch']] for p in packets)
assert all(p['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena'] for p in packets)
assert read_json(ROOT/'status.json')['returncode'] == 0
assert read_json(ROOT/'queue-status.json')['stage'] == 'complete'
backup = read_json(ROOT/'backup.json')
assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
rows, changes = [], []
for path, packet in zip(paths[1:], packets):
    rows.extend(audit(path))
    for base in ('load_joint16', 'load_joint16local'):
        old = packet['arms'][base+'_quiet_metadata']
        new = packet['arms'][base+'_positive_quiet_metadata']
        before, after = old['timing'], new['timing']
        changes.append(dict(batch=packet['batch'], allocation='global' if base=='load_joint16' else 'independent',
            before_tokens_per_second=old['tokens_per_second'], after_tokens_per_second=new['tokens_per_second'],
            throughput_ratio=new['tokens_per_second']/old['tokens_per_second'],
            before_core=before['recurrent_forwards'], after_core=after['recurrent_forwards'],
            before_rows_per_token=before['loop_rows_per_decoded_token'], after_rows_per_token=after['loop_rows_per_decoded_token']))
with (ROOT/'metrics.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified', timed_development_arms=24,
    short_validation_arms=8, all_outputs_match_shared_ar=True, same_physical_arena=True,
    changes=changes, sources={p.name:sha256_file(p) for p in paths},
    scope='Independent Diverse16 development controls; no formal mixed64 or full SOTA coverage'), indent=2)+'\n')
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
labels = {'load_joint16_quiet_metadata':'Old global', 'load_joint16local_quiet_metadata':'Old local',
          'load_joint16_positive_quiet_metadata':'Positive global', 'load_joint16local_positive_quiet_metadata':'Positive local'}
for ax, field, title in zip(axes, ('tokens_per_second','recurrent_forwards','rows_per_decode_token'),
    ('Output tokens / second','Actual core forwards','Actual core rows / decoded token')):
    for name, label in labels.items():
        ax.plot((1,4,64), [next(r[field] for r in rows if r['batch']==b and r['arm']==name) for b in (1,4,64)], 'o-', label=label)
    ax.set_xscale('log',base=2); ax.set_xticks((1,4,64),('1','4','64')); ax.set_title(title); ax.set_xlabel('Batch size'); ax.grid(alpha=.2)
axes[0].legend(fontsize=8); fig.suptitle('Huginn positive-confidence pruning: less work does not guarantee speed')
fig.savefig(ROOT/'positive-confidence.png',dpi=140); plt.close(fig)
table = ''.join(f'<tr><td>{r["batch"]}</td><td>{r["allocation"]}</td><td>{r["before_tokens_per_second"]:.3f}</td><td>{r["after_tokens_per_second"]:.3f}</td><td>{r["throughput_ratio"]:.4f}</td><td>{r["before_core"]}→{r["after_core"]}</td><td>{r["before_rows_per_token"]:.3f}→{r["after_rows_per_token"]:.3f}</td></tr>' for r in sorted(changes,key=lambda r:r['batch']))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>正阈值剪枝实测</title><style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}</style><h1>近零阈值删除更多候选，但没有净吞吐收益</h1><p>Huginn独立开发输入，24测速臂、8短验证臂全部匹配共享AR、无OOM；全轮同卡同物理arena。每臂一次，精度、模型、输入和其他算法参数相同。</p><img src="positive-confidence.png" alt="正阈值前后随batch变化的吞吐、串行core和计算行"><table><tr><th>B</th><th>分配</th><th>原token/s</th><th>正阈值token/s</th><th>比例</th><th>core</th><th>行/token</th></tr>'''+table+'''</table><p>B1的core保持536，计算行减少约23%，吞吐变化在±1%内。B4/B64全局版减少行但增加串行core，吞吐略降。没有证据支持将正阈值作为性能默认值。</p><p>不同B使用Diverse16的不同输入前缀，B64重复16条四份；曲线不是纯batch因果效应。有限对照没有包含全部九个基线，B1未测CopyLoop，不能据此声称SOTA。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直传备份</a> · <a href="README.md">结论与限制</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(changes))
