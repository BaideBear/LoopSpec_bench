"""Verify completed row-cap/head controls separately from short validation."""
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
rows = audit(ROOT/'001.json.gz')
smoke = audit(ROOT/'000.json.gz')
assert len(rows) == 7 and len(smoke) == 3
receipt = read_json(ROOT/'001.json.gz')
assert (receipt['model'], receipt['batch'], receipt['tokens']) == ('huginn-3.5b', 64, 128)
for row in rows:
    arm = receipt['arms'][row['arm']]
    row.update(arm['physical_readout'], peak_rows=arm['timing']['max_width'])
    if row['arm'].startswith('feedback3'): assert row['peak_rows'] <= 4*64
a,b = [receipt['arms'][key] for key in ('conditional4r81608','conditional4r81608_selective')]
assert a['timing']['loop_rows'] == b['timing']['loop_rows']
assert a['timing']['recurrent_forwards'] == b['timing']['recurrent_forwards']
assert a['physical_readout']['coda_rows'] == b['physical_readout']['coda_rows']
assert b['physical_readout']['vocabulary_rows'] < a['physical_readout']['vocabulary_rows']
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=7,
    short_validation_arms=3,all_outputs_match_shared_ar=True,scope='Once per arm; development only; not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['AR','WFD8','N4 R8/16','Global N3','Local N3','Conditional N4','Conditional + selected head']
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,field,label in zip(axes,('tokens_per_second','rows_per_decode_token'),
                         ('Output tokens / second','Executed loop rows / decoded token')):
    ax.bar(labels,[r[field] for r in rows]);ax.set_ylabel(label)
    ax.tick_params(axis='x',labelrotation=50,labelsize=8);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: pipeline row caps and actual vocabulary selection\nGPU6; diverse16 prompts; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-work.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['peak_rows']}</td><td>{r['vocabulary_rows']}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>Huginn B64 新控制</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：行预算与真实词表选择</h1><p>七个测速臂全部匹配同卡共享 AR；另有三臂短验证。
峰值行数限制和词表投影减少均已发生，但尚未超过 WFD8。未达到正式 mixed64 的目标。</p>
<img src="throughput-work.png"><table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>峰值计算行</th><th>词表投影总行</th></tr>'''
    +table+'</table><p><a href="README.md">实验解释</a> · <a href="metrics.csv">数据</a> · <a href="../report_20261204.html">先前开发实验图表</a></p>\n')
print('Verified seven timing arms and three short validation arms')
