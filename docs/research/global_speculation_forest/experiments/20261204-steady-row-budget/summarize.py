"""Audit steady-row GPU controls; retain neutral and negative results."""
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
assert len(audit(paths[0])) == 10
packets = [read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets] == [64, 8, 1]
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
        old = packet['arms'][base+'_ouro']
        new = packet['arms'][base.replace('load_joint16','steady_rows')+'_ouro']
        before, after = old['timing'], new['timing']
        changes.append(dict(batch=packet['batch'], allocation='global' if base=='load_joint16' else 'independent',
            before_tokens_per_second=old['tokens_per_second'], after_tokens_per_second=new['tokens_per_second'],
            throughput_ratio=new['tokens_per_second']/old['tokens_per_second'],
            before_core=before['recurrent_forwards'], after_core=after['recurrent_forwards'],
            before_rows_per_token=before['loop_rows_per_decoded_token'], after_rows_per_token=after['loop_rows_per_decoded_token']))
with (ROOT/'metrics.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified', timed_development_arms=30,
    short_validation_arms=10, all_outputs_match_shared_ar=True, same_physical_arena=True,
    changes=changes, sources={p.name:sha256_file(p) for p in paths},
    scope='Independent Diverse16 development controls; no formal mixed64 or full SOTA coverage'), indent=2)+'\n')
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
labels = {'load_joint16_ouro':'Old global', 'load_joint16local_ouro':'Old local',
          'steady_rows_ouro':'Steady global', 'steady_rowslocal_ouro':'Steady local'}
for ax, field, title in zip(axes, ('tokens_per_second','recurrent_forwards','rows_per_decode_token'),
    ('Output tokens / second','Actual core forwards','Actual core rows / decoded token')):
    for name, label in labels.items():
        ax.plot((1,8,64), [next(r[field] for r in rows if r['batch']==b and r['arm']==name) for b in (1,8,64)], 'o-', label=label)
    ax.set_xscale('log',base=2); ax.set_xticks((1,8,64),('1','8','64')); ax.set_title(title); ax.set_xlabel('Batch size'); ax.grid(alpha=.2)
axes[0].legend(fontsize=8); fig.suptitle('Ouro steady row budget: broader B8 helps, broader B64 tail regresses')
fig.savefig(ROOT/'steady-row-budget.png',dpi=140); plt.close(fig)
table = ''.join(f'<tr><td>{r["batch"]}</td><td>{r["allocation"]}</td><td>{r["before_tokens_per_second"]:.3f}</td><td>{r["after_tokens_per_second"]:.3f}</td><td>{r["throughput_ratio"]:.4f}</td><td>{r["before_core"]}→{r["after_core"]}</td><td>{r["before_rows_per_token"]:.3f}→{r["after_rows_per_token"]:.3f}</td></tr>' for r in sorted(changes,key=lambda r:r['batch']))
(ROOT/'report.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>稳态行预算开发实验</title><style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}</style><h1>扩大B8宽度有效，但B64尾部扩大反而退化</h1><p>Ouro-1.4B独立开发输入，30个测速臂与10个短验证臂全部匹配共享AR，无OOM；同一GPU6、同一物理arena，每臂一次。</p><img src="steady-row-budget.png" alt="稳态行预算的吞吐、core次数与实际计算行"><table><tr><th>B</th><th>分配</th><th>原token/s</th><th>新token/s</th><th>比例</th><th>core</th><th>行/token</th></tr>"""+table+"""</table><p>B8全局约提升3.6%、等分约提升6.3%；等分183.15 token/s仍略低于LoopFill184.15。B64全局与等分均下降，尽管core从256降至249。B1工作与原规则相同，吞吐小幅下降。</p><p>没有证据支持把这条规则作为全档位默认值，全局分配也未超过同总预算等分。不同B输入前缀不同，B64重复16输入四次；单次结果不代表稳健或完整SOTA，未包含PackLoop等全部九对手。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直传备份</a> · <a href="README.md">结论与边界</a> · <a href="../index.html">全部报告</a></p></html>""")
print(json.dumps(changes))
