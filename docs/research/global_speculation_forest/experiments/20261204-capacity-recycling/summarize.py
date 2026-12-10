"""Audit the fixed-envelope control and plot actual throughput and tail budgets."""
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
assert len(rows)==6 and len(smoke)==4
receipt=read_json(ROOT/'001.json.gz')
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
assert read_json(ROOT/'status.json')['stage']=='complete'
for row in rows:
    arm=receipt['arms'][row['arm']];t=arm['timing'];f=t.get('forest')
    row.update(peak_rows=t['max_width'],first_finish=min(r['loop_steps'] for r in t['requests']),
               last_finish=max(r['loop_steps'] for r in t['requests']))
    if f:
        assert f['config']['share_readout_cache'] is True and row['peak_rows']<=256
        assert (f['config']['budget_scope']=='capacity') == row['arm'].endswith('_recycle')
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=6,
    short_validation_arms=4,all_outputs_match_shared_ar=True,scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log','runtime-snapshot.json')}),indent=2)+'\n')
labels=['AR','WFD8','Global N3','Global recycled','Local N3','Uniform recycled']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,field,label in zip(axes,('tokens_per_second','recurrent_forwards'),
                         ('Output tokens / second','Actual recurrent forwards')):
    ax.bar(labels,[r[field] for r in rows]);ax.set_ylabel(label)
    ax.tick_params(axis='x',labelrotation=40,labelsize=9);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: fixed-envelope recycling\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-forwards.png',dpi=140);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for ax,prefix,title in zip(axes,('feedback3r816raw_shared','feedback3r816rawlocal_shared'),('Global confidence','Uniform per request')):
    for suffix,color in (('','#2563eb'),('_recycle','#d97706')):
        trace=receipt['arms'][prefix+suffix]['timing']['forest']['pruning']['trace']
        tail=[e for e in trace if e['step']>=1000]
        x=[e['step'] for e in tail]
        name='Recycled' if suffix else 'Shrinking'
        ax.plot(x,[e['budget'] for e in tail],label=name+' budget',color=color,linestyle='--')
        ax.plot(x,[e['kept'] for e in tail],label=name+' retained',color=color)
    ax.set_title(title);ax.set_xlabel('Recurrent forward index');ax.set_ylabel('Candidate rows (excluding roots)')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.suptitle('Tail capacity grows, but retained candidates seldom fill it')
fig.savefig(ROOT/'tail-budget.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['speedup']:.3f}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['recurrent_forwards']}</td><td>{r['rows_per_decode_token']:.3f}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>固定总行预算回收</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：固定总行预算回收</h1><p>六个测速臂全部匹配同卡共享 AR；另有四臂短验证。
均分回收版 321.8 token/s，与本轮 WFD8 的 322.1 接近，但没有超过。置信度全局回收为 301.4，仍退化。
未达到正式 mixed64 的目标。</p><p>回收前后 recurrent forward 数分别保持 1320（全局）和 1280（均分）。
尾部额度增加但候选不足，没有缩短批次最长串行路径。单次耗时变化不能归因于有效等待减少。</p>
<img src="throughput-forwards.png" alt="吞吐与实际 forward 次数">
<table><tr><th>方法</th><th>× AR</th><th>输出 token/s</th><th>Forward 数</th><th>每 token 计算行</th></tr>'''
    +table+'''</table><img src="tail-budget.png" alt="尾部候选预算及实际保留量">
<p>本轮 WFD8 比上一轮低约 10.8%，记录运行时快照但无法据此归因。结果按各自同轮 AR 单独报告，
不跨轮挑选分母或补重复计时。</p><p><a href="README.md">实验解释</a> · <a href="metrics.csv">指标</a> ·
<a href="../20261204-shared-coda/report.html">共享 coda 对照</a></p>\n''')
print('Verified six timing arms and four short validation arms')
