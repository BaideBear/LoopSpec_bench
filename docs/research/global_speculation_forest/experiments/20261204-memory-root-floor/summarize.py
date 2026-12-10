"""Audit decayed draft memory, its observed matches, and actual model work."""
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
assert len(rows)==5 and len(smoke)==2
receipt=read_json(ROOT/'001.json.gz')
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
assert read_json(ROOT/'status.json')['stage']=='complete'
base='feedback3r816raw_shared_events_memory'
raw,floor=[receipt['arms'][key]['timing']['forest']['config'] for key in (base,base+'_rootfloor')]
assert {k for k in raw if raw[k]!=floor[k]}=={'reserve_root_draft'}
assert not raw['reserve_root_draft'] and floor['reserve_root_draft']
fields=('updates','eligible_edges','raised_edges','raised_zero_edges','raised_computed_edges',
        'matched_children','matched_progress')
for row in rows:
    arm=receipt['arms'][row['arm']];t=arm['timing'];f=t.get('forest')
    row.update(peak_rows=t['max_width'],coda_rows=arm['physical_readout']['coda_rows'],
        lost_root_steps=f['pruning']['root_draft']['lost_request_steps'] if f else 0,
        summed_request_steps=sum(v['loop_steps'] for v in t['requests']))
    row.update({k:sum(v[k] for v in f['feedback_memory'].values()) if f else 0 for k in fields})
    assert not arm['frontier_state']['enabled'] and not arm['physical_state']['enabled']
    if f:
        assert f['config']['share_readout_cache'] and f['config']['event_accounting'] and row['peak_rows']<=256
        assert (f['config']['feedback_decay']==.5)==('_memory' in row['arm'])
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=5,
    short_validation_arms=2,all_outputs_match_shared_ar=True,only_root_draft_floor_changed_in_pair=True,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['AR','WFD8','Global latest','Global memory','Memory + root floor']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,field,label in zip(axes,('tokens_per_second','recurrent_forwards'),
                         ('Output tokens / second','Actual recurrent forwards')):
    ax.bar(labels,[r[field] for r in rows]);ax.set_ylabel(label)
    ax.tick_params(axis='x',labelrotation=40,labelsize=9);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: memory + root-draft floor\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-forwards.png',dpi=140);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for label,row in zip(labels[1:],rows[1:]):
    steps=sorted(r['loop_steps'] for r in receipt['arms'][row['arm']]['timing']['requests'])
    ax.plot([100*(i+1)/len(steps) for i in range(len(steps))],steps,label=label)
ax.set_xlabel('Completed-request percentile');ax.set_ylabel('Serial loop steps per request')
ax.set_title('Same inputs: per-request serial work and batch tail');ax.legend(fontsize=9);ax.grid(alpha=.2)
fig.savefig(ROOT/'request-tail.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['recurrent_forwards']}</td><td>{r['rows_per_decode_token']:.3f}</td><td>{r['lost_root_steps']}</td><td>{r['summed_request_steps']}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>历史记忆与首草稿保护</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：历史记忆与首草稿保护</h1><p>五个测速臂全部匹配同卡共享 AR；另有两臂短验证。
记忆与保护版配对只改变首草稿保护，均采用事件记账、N3、R8/16、共享 coda 和精确提交。
每臂一次；这是开发实验，未进入正式 mixed64。</p>
<img src="throughput-forwards.png" alt="吞吐与实际 forward 次数">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>Forward 数</th><th>每 token 计算行</th><th>丢失首草稿的请求步</th><th>请求串行 loop 总数</th></tr>'''
    +table+'''</table><p>保护消除了四次丢失首草稿的请求步，最长路径从 1384 缩短至 1344；
仍比不使用历史记忆的 1320 更长，吞吐仍未超过 WFD8。</p>
<img src="request-tail.png" alt="请求串行执行量与尾部">
<p><a href="README.md">实验结论与限制</a> · <a href="metrics.csv">指标</a> ·
<a href="../20261204-feedback-memory/report.html">上轮历史记忆对照</a></p>\n''')
print('Verified five timing arms and two short validation arms')
for r in rows:print(r['arm'],r['tokens_per_second'],r['recurrent_forwards'],r['rows_per_decode_token'],
                   'raised',r['raised_edges'],'matched',r['matched_children'])
