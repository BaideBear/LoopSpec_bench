"""Rebuild the paired shared-coda comparison from verified raw receipts."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
rows=audit(ROOT/'001.json.gz');smoke=audit(ROOT/'000.json.gz')
assert len(rows)==8 and len(smoke)==4
receipt=read_json(ROOT/'001.json.gz')
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
assert read_json(ROOT/'status.json')['stage']=='complete'
for row in rows:
    arm=receipt['arms'][row['arm']]
    row.update(arm['physical_readout'],peak_rows=arm['timing']['max_width'])
    assert not row['selective_vocabulary_head']
    if row['arm'].startswith('feedback3'):assert row['peak_rows']<=256
    if row['arm'].endswith('_shared'):
        assert arm['timing']['forest']['config']['share_readout_cache'] is True
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=8,
    short_validation_arms=4,all_outputs_match_shared_ar=True,scope='One batch per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['AR','WFD8','N4 R8 separate','N4 R8 shared','N4 R8/16 separate',
        'N4 R8/16 shared','Global N3 shared','Local N3 shared']
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,field,label in zip(axes,('tokens_per_second','rows_per_decode_token'),
                         ('Output tokens / second','Executed loop rows / decoded token')):
    ax.bar(labels,[r[field] for r in rows]);ax.set_ylabel(label)
    ax.tick_params(axis='x',labelrotation=50,labelsize=8);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: latest shared coda cache control\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-work.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['recurrent_forwards']}</td><td>{r['peak_rows']}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>共享 coda 缓存对照</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：共享 coda 缓存对照</h1><p>八个测速臂全部匹配同卡共享 AR；另有四臂短验证。
共享缓存改变 draft 的上下文，是独立算法变体。该轮最好 Forest 为 334.0 token/s，WFD8 为 361.1 token/s，仍低约 7.5%。
未达到正式 mixed64 的目标。</p><img src="throughput-work.png" alt="各方法吞吐与实际循环计算行数">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>Forward 数</th><th>峰值计算行</th></tr>'''
    +table+'</table><p><a href="README.md">实验解释</a> · <a href="metrics.csv">原始指标</a> · <a href="../20261204-rowcap-selective/report.html">行预算和词表选择对照</a></p>\n')
print('Verified eight timing arms and four short validation arms')
