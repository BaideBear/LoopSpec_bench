"""Audit identical-work state-storage pairs and rebuild their comparison."""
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
    a,b=[receipt['arms'][key]['timing'] for key in (base,base+'_bank')]
    assert all(a[k]==b[k] for k in ('recurrent_forwards','loop_rows','loop_steps','decoded_tokens'))
    for x,y in zip(a['requests'],b['requests'],strict=True):
        assert all(x[k]==y[k] for k in ('request_id','input_sha256','output_sha256','loop_steps','loop_rows'))
for row in rows:
    state=receipt['arms'][row['arm']]['physical_state'];row.update(state)
    assert state['enabled']==row['arm'].endswith('_bank')
    row['copied_state_rows']=sum(v for k,v in state.items() if k.endswith(('_stored','_gathered')))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=7,
    short_validation_arms=4,all_outputs_match_shared_ar=True,all_three_pairs_same_model_work=True,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['WFD8','Global N3 R8/16','Local N3 R8/16']
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for suffix,label,offset,color in (('','Views + stack',-.18,'#2563eb'),('_bank','Slot gather/scatter',.18,'#d97706')):
    axes[0].bar([i+offset for i in range(3)],
        [receipt['arms'][base+suffix]['tokens_per_second'] for base in bases],width=.36,label=label,color=color)
axes[0].set_xticks(range(3),labels);axes[0].set_ylabel('Output tokens / second');axes[0].legend(fontsize=9)
copies=[next(r for r in rows if r['arm']==base+'_bank')['copied_state_rows'] for base in bases]
axes[1].bar(labels,[v/1e6 for v in copies],color='#d97706');axes[1].set_ylabel('Added state row copies (millions)')
for ax in axes:ax.grid(axis='y',alpha=.2);ax.tick_params(axis='x',labelrotation=15)
fig.suptitle('Huginn B64: tensor-state storage is slower at identical model work\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-copies.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['arm']}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['copied_state_rows']}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>统一状态存储对照</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：统一执行器状态存储</h1><p>七个测速臂全部匹配同卡共享 AR，另有四臂短验证。
WFD、全局 Forest、逐请求 Forest 各自的开/关对照具有相同每请求模型工作量和输出。
状态槽位方案分别慢约 21.7%、11.6%、12.4%，不启用为默认。</p>
<img src="throughput-copies.png" alt="相同模型工作量的吞吐及新增状态复制行">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>槽位读写行</th></tr>'''
    +table+'</table><p>缓冲区实际分配 284,613,120 字节。额外搬运与吞吐退化同时出现，尚未单独分解 kernel、索引传输和主机开销。</p>'
    '<p><a href="README.md">实验解释</a> · <a href="metrics.csv">指标</a> · <a href="../20261204-root-draft-floor/report.html">首草稿保护实验</a></p>\n')
print('Verified seven timing arms and four short validation arms; all storage pairs have identical model work')
