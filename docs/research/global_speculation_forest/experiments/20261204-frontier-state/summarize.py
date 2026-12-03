"""Audit identical-work frontier-reuse pairs and rebuild their comparison."""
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
assert len(rows)==7 and len(smoke)==4
receipt=read_json(ROOT/'001.json.gz')
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
assert read_json(ROOT/'status.json')['stage']=='complete'
bases=['wavefront','feedback3r816raw_shared','feedback3r816rawlocal_shared']
for base in bases:
    a,b=[receipt['arms'][key]['timing'] for key in (base,base+'_frontier')]
    assert all(a[k]==b[k] for k in ('recurrent_forwards','loop_rows','loop_steps','decoded_tokens'))
    for x,y in zip(a['requests'],b['requests'],strict=True):
        assert all(x[k]==y[k] for k in ('request_id','input_sha256','output_sha256','loop_steps','loop_rows'))
for row in rows:
    state=receipt['arms'][row['arm']]['frontier_state'];row.update(state)
    assert state['enabled']==row['arm'].endswith('_frontier')
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=7,
    short_validation_arms=4,all_outputs_match_shared_ar=True,all_three_pairs_same_model_work=True,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['WFD8','Global N3 R8/16','Local N3 R8/16']
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for suffix,label,offset,color in (('','Views + stack',-.18,'#2563eb'),('_frontier','Intact frontier reuse',.18,'#d97706')):
    axes[0].bar([i+offset for i in range(3)],
        [receipt['arms'][base+suffix]['tokens_per_second'] for base in bases],width=.36,label=label,color=color)
axes[0].set_xticks(range(3),labels);axes[0].set_ylabel('Output tokens / second');axes[0].legend(fontsize=9)
hits=[next(r for r in rows if r['arm']==base+'_frontier') for base in bases]
assert all(r['hits'] > 0 for r in hits)
axes[1].bar(labels,[100*r['hits']/r['lookups'] for r in hits],color='#d97706');axes[1].set_ylabel('Forwards reusing intact tensors (%)');axes[1].set_ylim(0,100)
for ax in axes:ax.grid(axis='y',alpha=.2);ax.tick_params(axis='x',labelrotation=15)
fig.suptitle('Huginn B64: mixed throughput changes at identical model work\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-reuse.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['arm']}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['hits']}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>整批状态复用对照</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：完整前沿状态复用</h1><p>七个测速臂全部匹配同卡共享 AR，另有四臂短验证。
WFD、全局 Forest、逐请求 Forest 各自的开/关对照具有相同每请求模型工作量和输出。
复用方案下 WFD、全局 Forest 分别慢约 4.4%、1.6%，逐请求 Forest 快约 4.4%，均未超过原 WFD8；保持默认关闭。</p>
<img src="throughput-reuse.png" alt="相同模型工作量的吞吐及完整前沿命中率">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>完整前沿命中次数</th></tr>'''
    +table+'</table><p>约 87.5% forward 直接复用完整状态，实际执行量一致。单次配对变化不构成稳健提速结论；未分解各项主机开销。</p>'
    '<p><a href="README.md">实验解释</a> · <a href="metrics.csv">指标</a> · <a href="../20261204-tensor-state-bank/report.html">显式状态槽位实验</a></p>\n')
print('Verified seven timing arms and four short validation arms; all frontier pairs have identical model work')
