"""Audit the event-based versus per-step work accounting comparison."""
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
assert len(rows)==6 and len(smoke)==3
receipt=read_json(ROOT/'001.json.gz')
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
assert read_json(ROOT/'status.json')['stage']=='complete'
bases=['feedback3r816raw_shared','feedback3r816rawlocal_shared']
for base in bases:
    raw,progress=[receipt['arms'][key]['timing']['forest']['config'] for key in (base,base+'_events')]
    assert {k for k in raw if raw[k]!=progress[k]}=={'event_accounting'}
    assert raw['event_accounting'] is False and progress['event_accounting'] is True
    assert receipt['arms'][base]['physical_readout']==receipt['arms'][base+'_events']['physical_readout']
    a,b=[receipt['arms'][key]['timing'] for key in (base,base+'_events')]
    assert all(a[k]==b[k] for k in ('recurrent_forwards','loop_rows','loop_steps','decoded_tokens'))
    for x,y in zip(a['requests'],b['requests'],strict=True):
        assert all(x[k]==y[k] for k in ('request_id','input_sha256','output_sha256','loop_steps','loop_rows'))
    for field in ('work','suffix','generation','readout_gates'):
        assert a['forest'][field]==b['forest'][field]
    assert {k:v for k,v in a['forest']['pruning'].items() if k!='seconds'}=={k:v for k,v in b['forest']['pruning'].items() if k!='seconds'}
for row in rows:
    arm=receipt['arms'][row['arm']];t=arm['timing'];f=t.get('forest')
    row.update(peak_rows=t['max_width'],first_finish=min(r['loop_steps'] for r in t['requests']),
               last_finish=max(r['loop_steps'] for r in t['requests']),
               coda_rows=arm['physical_readout']['coda_rows'])
    assert not arm['frontier_state']['enabled'] and not arm['physical_state']['enabled']
    if f:
        assert f['config']['share_readout_cache'] and row['peak_rows']<=256
        assert f['config']['event_accounting']==row['arm'].endswith('_events')
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=6,
    short_validation_arms=3,all_outputs_match_shared_ar=True,same_model_work_and_diagnostics_in_both_pairs=True,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['AR','WFD8','Global original','Global events','Local original','Local events']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,field,label in zip(axes,('tokens_per_second','recurrent_forwards'),
                         ('Output tokens / second','Actual recurrent forwards')):
    ax.bar(labels,[r[field] for r in rows]);ax.set_ylabel(label)
    ax.tick_params(axis='x',labelrotation=40,labelsize=9);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: identical-work event-based accounting\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-forwards.png',dpi=140);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for label,row in zip(labels[1:],rows[1:]):
    steps=sorted(r['loop_steps'] for r in receipt['arms'][row['arm']]['timing']['requests'])
    ax.plot([100*(i+1)/len(steps) for i in range(len(steps))],steps,label=label)
ax.set_xlabel('Completed-request percentile');ax.set_ylabel('Serial loop steps per request')
ax.set_title('Same inputs: per-request serial work and batch tail');ax.legend(fontsize=9);ax.grid(alpha=.2)
fig.savefig(ROOT/'request-tail.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['recurrent_forwards']}</td><td>{r['rows_per_decode_token']:.3f}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>事件记账开销对照</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：在提交和丢弃时记账</h1><p>六个测速臂全部匹配同卡共享 AR；另有三臂短验证。
两组配对只改变记账方式，输出、逐请求执行量、suffix 来源和完整剪枝轨迹一致。保持 N3、R8/16、共享 coda 与精确提交。
只计时一次；这是开发实验，未进入正式 mixed64。</p>
<img src="throughput-forwards.png" alt="吞吐与实际 forward 次数">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>Forward 数</th><th>每 token 计算行</th></tr>'''
    +table+'''</table><img src="request-tail.png" alt="请求串行执行量与尾部">
<p><a href="README.md">实验结论与限制</a> · <a href="metrics.csv">指标</a> ·
<a href="../20261204-remaining-residency/report.html">剩余工作排序对照</a></p>\n''')
print('Verified six timing arms and three short validation arms')
for row in rows:print(row['arm'],row['tokens_per_second'],row['recurrent_forwards'],row['rows_per_decode_token'])
