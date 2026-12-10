"""Audit same-card local quota borrowing, then plot the three new batch bands."""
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
status=read_json(ROOT/'status.json')
assert status['stage']=='complete' and [r['verified_arms'] for r in status['terminal']]==[6]*4
paths=[ROOT/f'{i:03d}.json.gz' for i in range(4)]
receipts=[read_json(p) for p in paths]
assert [r['batch'] for r in receipts]==[2,64,32,16]
assert [r['tokens'] for r in receipts]==[16,128,128,128]
for field in ('model','code_commit','gpu_uuid','inputs_sha256'):
    assert len({r[field] for r in receipts})==1,(field,'incompatible receipts')
G='feedback3r816raw_shared_events_quiet_metadata'
L='feedback3r816rawlocal_shared_events_quiet_metadata'
B='feedback3r816raw_shared_events_borrow_quiet_metadata'
W='wavefront_quiet_metadata'
rows=[]
for path,receipt in zip(paths,receipts,strict=True):
    audited=audit(path)
    assert len(audited)==6
    cfg={k:receipt['arms'][k]['timing']['forest']['config'] for k in (G,L,B)}
    assert {k for k in cfg[G] if cfg[G][k]!=cfg[L][k]}=={'allocation'}
    assert {k for k in cfg[G] if cfg[G][k]!=cfg[B][k]}=={'reserve_local_budget'}
    if receipt['tokens']==16:continue
    assert receipt['input_ids']==receipts[1]['input_ids'][:receipt['batch']]
    ar_rate=receipt['arms']['ar_quiet_metadata']['tokens_per_second']
    for r in audited:
        t=receipt['arms'][r['arm']]['timing']
        r.update(same_execution_ar_speedup=r['tokens_per_second']/ar_rate,
                 max_request_steps=max(q['loop_steps'] for q in t['requests']),
                 mean_request_steps=sum(q['loop_steps'] for q in t['requests'])/receipt['batch'],
                 pruning_seconds=t.get('forest',{}).get('pruning',{}).get('seconds'),
                 receipt=path.name)
        rows.append(r)
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
borrowing={r['batch']:r['arms'][B]['timing']['forest']['pruning']['borrowing_selection'] for r in receipts[1:]}
comparisons={}
for r in receipts[1:]:
    local,borrow=[r['arms'][k] for k in (L,B)]
    a,b=[x['timing'] for x in (local,borrow)]
    pairs=list(zip(a['requests'],b['requests'],strict=True))
    assert all(x['request_id']==y['request_id'] for x,y in pairs)
    comparisons[r['batch']]=dict(
        throughput_change=borrow['tokens_per_second']/local['tokens_per_second']-1,
        executed_rows_change=b['loop_rows']/a['loop_rows']-1,
        mean_request_steps_change=b['loop_steps']/a['loop_steps']-1,
        longest_steps_change=max(y['loop_steps'] for _,y in pairs)-max(x['loop_steps'] for x,_ in pairs),
        request_steps_improved=sum(y['loop_steps']<x['loop_steps'] for x,y in pairs),
        request_steps_worsened=sum(y['loop_steps']>x['loop_steps'] for x,y in pairs),
        request_steps_unchanged=sum(y['loop_steps']==x['loop_steps'] for x,y in pairs))
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=6,
    timed_development_arms=18,all_outputs_match_shared_ar=True,
    scope='Same-card development, once per arm, not frozen mixed64; current-tree local quota only',
    config_differences_verified=True,borrowing_selection=borrowing,borrow_vs_local=comparisons,
    sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={W:'WFD8',G:'Global N3',L:'Local N3',B:'Local N3 + borrow'}
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
fields=['tokens_per_second','same_execution_ar_speedup','recurrent_forwards','rows_per_decode_token']
ylabels=['Output tokens / second','Speedup over metadata AR','Actual recurrent core calls','Executed rows / decode token']
for arm,label in labels.items():
    values=sorted([r for r in rows if r['arm']==arm],key=lambda r:r['batch'])
    for ax,field in zip(axes.flat,fields):
        ax.plot([r['batch'] for r in values],[r[field] for r in values],
                marker='x' if arm==B else 's' if arm==L else 'o',
                linestyle='--' if arm==B else '-',label=label)
for ax,label in zip(axes.flat,ylabels):
    ax.set_xscale('log',base=2);ax.set_xticks([16,32,64],[16,32,64]);ax.set_xlabel('Batch size')
    ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Huginn: local quota before confidence borrowing (metadata executor)\nDiverse16 development prompts; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'batch-curves.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['batch']}</td><td>{r['arm']}</td><td>{r['tokens_per_second']:.2f}</td><td>{r['same_execution_ar_speedup']:.3f}</td><td>{r['recurrent_forwards']}</td><td>{r['rows_per_decode_token']:.3f}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn：保底额度后按置信度借用</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn：保底额度后按置信度借用</h1><p>B64/B32/B16 共 18 个开发测速臂，另有六臂短验证，全部匹配共享 AR。
一次加载后依次执行各档，代码、GPU、开发输入集合及各方法执行层相同，每臂只计时一次。
不是正式 mixed64 验收。</p><img src="batch-curves.png" alt="各batch的吞吐、相对AR加速、实际core次数与计算行">
<table><tr><th>Batch</th><th>方法</th><th>token/s</th><th>× metadata AR</th><th>实际 core 次数</th><th>每token计算行</th></tr>'''+table+'''</table>
<p>借用开关先保留当前各请求 Top-N3，再按 draft 路径分数分配剩余额度；不保证后续树不变。
原 AR 仅用于验证及记录公共执行优化；算法速度比以同卡 metadata AR 为对照。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="../index.html">全部报告</a></p></html>''')
print('Audited 6 short + 18 development arms')
for r in rows:print(r['batch'],r['arm'],round(r['tokens_per_second'],3),r['recurrent_forwards'],round(r['rows_per_decode_token'],3))
print(json.dumps(borrowing,indent=2))
print(json.dumps(comparisons,indent=2))
