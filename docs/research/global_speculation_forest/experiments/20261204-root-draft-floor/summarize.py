"""Audit the direct evidence for the root-draft starvation hypothesis."""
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
assert len(rows)==5 and len(smoke)==3
receipt=read_json(ROOT/'001.json.gz')
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
for row in rows:
    t=receipt['arms'][row['arm']]['timing'];f=t.get('forest')
    row.update(peak_rows=t['max_width'],eligible_request_steps=None,lost_request_steps=None,protected_request_steps=None)
    if f:
        row.update({k:f['pruning']['root_draft'][k] for k in ('eligible_request_steps','lost_request_steps','protected_request_steps')})
        assert t['max_width']<=256
a,b=[receipt['arms'][key]['timing'] for key in ('feedback3r816raw_shared','feedback3r816raw_shared_rootfloor')]
assert all(a[k]==b[k] for k in ('recurrent_forwards','loop_rows','loop_steps'))
assert a['forest']['pruning']['root_draft']['lost_request_steps']==0
for x,y in zip(a['requests'],b['requests'],strict=True):
    assert all(x[k]==y[k] for k in ('request_id','input_sha256','output_sha256','loop_steps','loop_rows'))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=5,
    short_validation_arms=3,all_outputs_match_shared_ar=True,root_floor_changed_executed_work=False,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log','handoff.json')}),indent=2)+'\n')
labels=['AR','WFD8','Global N3','Global + root floor','Local N3']
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,field,label in zip(axes,('tokens_per_second','recurrent_forwards'),('Output tokens / second','Actual recurrent forwards')):
    ax.bar(labels,[r[field] for r in rows]);ax.set_ylabel(label)
    ax.tick_params(axis='x',labelrotation=35,labelsize=9);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: protect one available root draft\nGPU7; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-forwards.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['recurrent_forwards']}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>首草稿保护对照</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：每请求首草稿保护</h1><p>五个测速臂全部匹配同卡共享 AR，另有三臂短验证。
原全局策略在 3376 个有合格首草稿的请求/选择步骤中，全部剪除的次数为零。
新增保护没有改变每请求执行行数、loop 步数或最长 forward 数；没有发现该批输入中的首草稿饥饿。</p>
<img src="throughput-forwards.png" alt="首草稿保护的吞吐与 forward 次数">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>Forward 数</th></tr>'''
    +table+'</table><p>仍未超过 WFD8。下一步转向共同执行器的状态管理成本，不继续围绕这一无效保护规则扫描参数。</p>'
    '<p><a href="README.md">实验解释</a> · <a href="metrics.csv">指标</a> · <a href="../20261204-capacity-recycling/report.html">前一轮预算回收</a></p>\n')
print('Verified five timing arms and three short validation arms; root floor changed no executed work')
