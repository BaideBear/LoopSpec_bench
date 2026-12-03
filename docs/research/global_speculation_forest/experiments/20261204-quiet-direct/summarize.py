"""Compare quiet scheduling with identical actual core calls and work."""
import csv
from copy import deepcopy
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
for base in ('ar','wavefront','feedback3r816raw_shared_events'):
    a,b=[receipt['arms'][key] for key in (base,base+'_quiet')]
    for name in ('recurrent_forwards','loop_rows','loop_steps','max_width','max_forward_requests'):
        assert a['timing'][name]==b['timing'][name],(base,name)
    for x,y in zip(a['timing']['requests'],b['timing']['requests'],strict=True):
        for name in ('request_id','input_sha256','output_sha256','loop_rows','loop_steps'):
            assert x[name]==y[name],(base,name)
    assert a['physical_readout']==b['physical_readout']
    if base.startswith('feedback'):
        fa,fb=[deepcopy(v['timing']['forest']) for v in (a,b)]
        for f in (fa,fb):
            f.pop('planning_seconds');f['pruning'].pop('seconds')
        assert fa==fb, 'Logical Forest counters/trace changed'
    assert b['timing']['quiet_scheduling']['coalesced_forwards']>0
    assert b['timing']['quiet_scheduling']['window']==8
for row in rows:
    arm=receipt['arms'][row['arm']];t=arm['timing']
    q=t.get('quiet_scheduling',dict(window=1,scheduler_steps=t['recurrent_forwards'],coalesced_forwards=0,max_span=1))
    row.update(q)
    row.update(coda_rows=arm['physical_readout']['coda_rows'],
               same_optimized_ar_ratio=row['tokens_per_second']/receipt['arms']['ar_quiet']['tokens_per_second'])
    assert not arm['frontier_state']['enabled'] and not arm['physical_state']['enabled']
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=6,
    short_validation_arms=4,all_outputs_match_shared_ar=True,
    identical_core_calls_rows_request_steps_coda_work_and_forest_trace=True,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
labels=['AR','AR quiet','WFD8','WFD8 quiet','Global N3','Global N3 quiet']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
axes[0].bar(labels,[r['tokens_per_second'] for r in rows]);axes[0].set_ylabel('Output tokens / second')
axes[1].bar(labels,[r['scheduler_steps'] for r in rows],label='Scheduler rounds')
axes[1].bar(labels,[r['coalesced_forwards'] for r in rows],bottom=[r['scheduler_steps'] for r in rows],
            label='Core calls without a new scheduler round')
axes[1].set_ylabel('Actual recurrent core calls');axes[1].legend(fontsize=8)
for ax in axes:
    ax.tick_params(axis='x',labelrotation=40,labelsize=9);ax.grid(axis='y',alpha=.2)
fig.suptitle('Huginn B64: direct quiet-frame construction\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-scheduling.png',dpi=140);plt.close(fig)
cpu=read_json(ROOT/'cpu-profile.json')
old=read_json(ROOT.parent/'20261204-quiet-windows/cpu-profile.json')
assert cpu['inputs']==old['inputs']
names=['ar','wavefront','forest']
for name in names:
    assert cpu['profiles'][name+':1']['total_calls']==old['profiles'][name+':1']['total_calls']
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for shift,label,source,mode in ((-.25,'Single-step',cpu,1),(0,'Reflective quiet frames',old,8),
                               (.25,'Direct quiet frames',cpu,8)):
    ax.bar([i+shift for i in range(3)],[source['profiles'][n+':'+str(mode)]['total_calls']/1e6 for n in names],
           width=.25,label=label)
ax.set_xticks(range(3),['AR','WFD8','Global N3']);ax.set_ylabel('Python calls (millions)')
ax.set_title('Local synthetic diagnostic only; not A800 timing');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
fig.savefig(ROOT/'cpu-calls.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{label}</td><td>{r['tokens_per_second']:.1f}</td><td>{r['speedup']:.3f}</td><td>{r['same_optimized_ar_ratio']:.3f}</td><td>{r['recurrent_forwards']}</td><td>{r['scheduler_steps']}</td></tr>"
              for label,r in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>直接构造连续无事件循环</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>Huginn B64：直接构造连续无事件循环</h1><p>六个测速臂全部匹配同卡共享 AR；另有四臂短验证。
AR、WFD8、全局 N3 均提供单步与 quiet window=8 对照，每臂一次。这是开发实验，未进入正式 mixed64。</p>
<img src="throughput-scheduling.png" alt="吞吐与实际core计算和调度轮数">
<table><tr><th>方法</th><th>输出 token/s</th><th>× 原 AR</th><th>× quiet AR</th><th>实际 core 次数</th><th>调度轮数</th></tr>'''
    +table+'''</table><p>三组配对的 core 次数、计算行、各请求串行步数和 coda 工作相同；
Forest 完整逻辑计数和剪枝轨迹也相同。减少的是调度轮数，模型计算次数没有减少。
计数维护在计时区间内；并未启用 CUDA Graph，不能把本结果解释为图捕获收益。</p>
<img src="cpu-calls.png" alt="本地合成诊断的Python调用数，不是GPU耗时">
<p><a href="README.md">实验结论与限制</a> · <a href="metrics.csv">指标</a> ·
<a href="../../quiet_windows.md">实现边界</a></p>\n''')
print('Verified six timing arms and four short validation arms, including pairwise work/trace identity')
for r in rows:print(r['arm'],r['tokens_per_second'],r['recurrent_forwards'],r['scheduler_steps'],r['coalesced_forwards'])
