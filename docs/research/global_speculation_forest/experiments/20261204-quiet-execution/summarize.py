"""Audit the layered scheduling/core/metadata controls, then plot all arms."""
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
receipt=read_json(ROOT/'001.json.gz')
rows=audit(ROOT/'001.json.gz');smoke=audit(ROOT/'000.json.gz')
assert len(rows)==12 and len(smoke)==7
assert read_json(ROOT/'status.json')['stage']=='complete'
assert (receipt['model'],receipt['batch'],receipt['tokens'])==('huginn-3.5b',64,128)
bases=['ar','wavefront','feedback3r816raw_shared_events']
suffixes=['','_quiet','_quiet_serial','_quiet_metadata']
for base in bases:
    reference=receipt['arms'][base]
    for suffix in suffixes[1:]:
        arm=receipt['arms'][base+suffix]
        for name in ('recurrent_forwards','loop_rows','loop_steps','max_width','max_forward_requests'):
            assert reference['timing'][name]==arm['timing'][name],(base,suffix,name)
        assert reference['physical_readout']==arm['physical_readout']
        for a,b in zip(reference['timing']['requests'],arm['timing']['requests'],strict=True):
            for name in ('request_id','input_sha256','output_sha256','loop_rows','loop_steps'):
                assert a[name]==b[name],(base,suffix,name)
        if base.startswith('feedback'):
            a,b=[deepcopy(x['timing']['forest']) for x in (reference,arm)]
            for f in (a,b):
                f.pop('planning_seconds');f['pruning'].pop('seconds')
            assert a==b,(base,suffix,'Forest work/trace')
    for suffix in suffixes[2:]:
        bulk=receipt['arms'][base+suffix]['quiet_execution']
        assert bulk['windows']>0 and bulk['mode']==suffix.split('_')[-1]
    assert (receipt['arms'][base+'_quiet_serial']['quiet_execution']['core_rows'] ==
            receipt['arms'][base+'_quiet_metadata']['quiet_execution']['core_rows'])
for row in rows:
    arm=receipt['arms'][row['arm']];t=arm['timing'];b=arm['quiet_execution']
    suffix=next(s for base in bases for s in suffixes if row['arm']==base+s)
    row['same_execution_ar_speedup']=row['tokens_per_second']/receipt['arms']['ar'+suffix]['tokens_per_second']
    row.update(b)
    q=t.get('quiet_scheduling',dict(window=1,scheduler_steps=t['recurrent_forwards'],coalesced_forwards=0,max_span=1))
    row.update(q)
    row.update(total_core_mapping_stages=t['recurrent_forwards']-b['core_forwards']+b['metadata_stages'],
               coda_rows=arm['physical_readout']['coda_rows'])
    assert not arm['frontier_state']['enabled'] and not arm['physical_state']['enabled']
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=12,
    short_validation_arms=7,all_outputs_match_shared_ar=True,
    identical_core_calls_rows_request_steps_coda_work_and_forest_trace=True,
    scope='Once per arm; development only, not mixed64',
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.name in
             ('000.json.gz','001.json.gz','plan.json','status.json','worker.log')}),indent=2)+'\n')
by_arm={r['arm']:r for r in rows}
labels=['AR','WFD8','Global N3']
stages=['Original','Quiet scheduler','Bulk serial','KV metadata reuse']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for base,label in zip(bases,labels):
    values=[by_arm[base+s] for s in suffixes]
    for ax,field in zip(axes,('tokens_per_second','total_core_mapping_stages')):
        ax.plot(stages,[r[field] for r in values],marker='o',label=label)
for ax in axes:
    ax.legend();ax.grid(alpha=.2);ax.tick_params(axis='x',labelrotation=25)
axes[0].set_ylabel('Output tokens / second')
axes[1].set_ylabel('Core KV mapping stages (derived count)')
fig.suptitle('Huginn B64: layered execution controls\nGPU6; diverse16 inputs; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'throughput-staging.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['arm']}</td><td>{r['tokens_per_second']:.2f}</td><td>{r['speedup']:.3f}</td><td>{r['same_execution_ar_speedup']:.3f}</td><td>{r['recurrent_forwards']}</td><td>{r['scheduler_steps']}</td><td>{r['total_core_mapping_stages']}</td><td>{r['coda_rows']}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><meta charset="utf-8"><title>连续core与KV路径元数据复用</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn B64：连续 core 与 KV 路径元数据复用</h1>
<p>AR、WFD8、全局 N3 各比较原路径、quiet 调度、连续 core（serial staging）和 KV 元数据复用。
十二个测速臂和七个短验证臂全部匹配共享 AR，每臂只测一次。这是开发实验，未进入正式 mixed64。</p>
<img src="throughput-staging.png" alt="同卡分层优化吞吐与core路径元数据构建次数">
<table><tr><th>方法</th><th>输出 token/s</th><th>× 原 AR</th><th>× 同执行路径 AR</th><th>实际 core 次数</th><th>调度轮数</th><th>core mapping 构建次数</th><th>coda 行</th></tr>'''
    +table+'''</table><p>各组所有配对的实际 core、计算行、请求串行步数、coda 工作一致，
Forest 完整逻辑计数与剪枝轨迹也一致。Mapping 构建数由逐次 core 与 bulk staging 计数推导，
只统计 recurrent core；不包含 prelude/coda，也不表示原生 attention metadata 初始化被省略。
此版本未启用 CUDA Graph。</p><p><a href="README.md">结论及限制</a> ·
<a href="metrics.csv">CSV</a> · <a href="../../quiet_execution_plan.md">实现边界</a></p>\n''')
print('Verified 12 timing + 7 short arms; paired work and traces unchanged')
for r in rows:print(r['arm'],round(r['tokens_per_second'],3),r['recurrent_forwards'],r['total_core_mapping_stages'])
