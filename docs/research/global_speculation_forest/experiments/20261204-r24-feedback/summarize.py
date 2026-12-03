"""Audit R24 feedback against matched R8/16 controls on the same physical arena."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
state=read_json(ROOT/'status.json')
assert state['stage']=='complete' and [r['verified_arms'] for r in state['terminal']]==[7,7]
paths=[ROOT/f'{i:03d}.json.gz' for i in range(2)]
packets=[read_json(p) for p in paths]
assert [(p['batch'],p['tokens']) for p in packets]==[(2,16),(64,128)]
for key in ('code_commit','gpu_uuid','model','inputs_sha256'):
    assert packets[0][key]==packets[1][key]
assert len(audit(paths[0]))==7
r=packets[1];rows=audit(paths[1]);assert len(rows)==7
assert r['allocated_draft_depths']==[4,8,16,24]
labels={'wavefront_quiet_metadata':'WFD8'}
comparisons={}
for suffix,allocation in (('','Global'),('local','Local')):
    old=f'feedback3r816raw{suffix}_shared_events_quiet_metadata'
    new=f'feedback3r81624raw{suffix}_shared_events_quiet_metadata'
    labels[old]=allocation+' R8/16';labels[new]=allocation+' R8/16/24'
    a,b=[r['arms'][k] for k in (old,new)]
    fa,fb=[v['timing']['forest'] for v in (a,b)]
    assert {k for k in fa['config'] if fa['config'][k]!=fb['config'][k]}=={'readout_depths'}
    assert fa['candidate_options']==fb['candidate_options']
    assert fb['draft_depths']==[8,16,24] and all('24' in d for d in fb['generation'].values())
    comparisons[allocation]=dict(throughput_change=b['tokens_per_second']/a['tokens_per_second']-1,
        core_change=b['timing']['recurrent_forwards']-a['timing']['recurrent_forwards'],
        executed_row_change=b['timing']['loop_rows']/a['timing']['loop_rows']-1,
        coda_row_change=b['physical_readout']['coda_rows']/a['physical_readout']['coda_rows']-1,
        vocabulary_row_change=b['physical_readout']['vocabulary_rows']/a['physical_readout']['vocabulary_rows']-1)
ar=r['arms']['ar_quiet_metadata']['tokens_per_second']
local=r['arms']['feedback3r816rawlocal_shared_events_quiet_metadata']['tokens_per_second']
for row in rows:
    arm=r['arms'][row['arm']];t=arm['timing'];f=t.get('forest',{})
    row.update(same_execution_ar_speedup=row['tokens_per_second']/ar,
        relative_to_local_r816=row['tokens_per_second']/local,
        max_request_steps=max(q['loop_steps'] for q in t['requests']),mean_request_steps=t['loop_steps']/r['batch'],
        coda_rows=arm['physical_readout']['coda_rows'],vocabulary_rows=arm['physical_readout']['vocabulary_rows'],
        generation_events_r24=sum(d.get('24',{}).get(a,0) for d in f.get('generation',{}).values() for a in ('wait','extend','fork')))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=7,timed_development_arms=7,
    all_outputs_match_shared_ar=True,only_readout_depths_changed_within_pair=True,
    scope='B64 development only, same arena and once per arm; not mixed64 or all-baseline SOTA',
    sources={p.name:sha256_file(p) for p in paths},comparisons=comparisons),indent=2)+'\n')
values=[next(x for x in rows if x['arm']==key) for key in labels]
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
for ax,field,title in zip(axes.flat,('tokens_per_second','recurrent_forwards','rows_per_decode_token','coda_rows'),
                        ('Output tokens / second','Actual recurrent core calls','Executed rows / decode token','Actual decode coda rows')):
    bars=ax.barh(list(labels.values()),[x[field] for x in values],color=['#4c78a8','#f28e2b','#e15759','#59a14f','#76b7b2'])
    ax.invert_yaxis();ax.set_xlabel(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8);ax.set_xlim(0,max(x[field] for x in values)*1.18)
fig.suptitle('Huginn B64: an additional R24 feedback on the same recurrent trajectory\nDiverse16 development prompts; 128 tokens/request; same metadata executor; once per arm')
fig.savefig(ROOT/'r24-controls.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{x['arm']}</td><td>{x['tokens_per_second']:.3f}</td><td>{x['same_execution_ar_speedup']:.3f}</td><td>{x['recurrent_forwards']}</td><td>{x['rows_per_decode_token']:.3f}</td><td>{x['coda_rows']}</td></tr>" for x in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn B64 R24 反馈对照</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn B64：额外 R24 反馈</h1><p>七臂短验证与七臂 B64 开发测速全部匹配同卡共享 AR。
每组全局／逐请求对照只改变读出深度；同一模型、物理 arena 和 metadata 执行路径，每臂一次。</p>
<img src="r24-controls.png" alt="R24额外反馈的吞吐、实际core次数、计算行和coda行">
<table><tr><th>方法</th><th>token/s</th><th>× metadata AR</th><th>实际 core 次数</th><th>每token计算行</th><th>实际 coda 行</th></tr>'''+table+'''</table>
<p>R24 仍是 draft 反馈，只有完整 R32 target 可以提交。coda/head 计数来自解码路径，不含 prefill 行；端到端耗时仍包含 prefill。结果不是正式 mixed64 或所有基线 SOTA 验收。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="../index.html">全部报告</a></p></html>''')
for row in rows:print(row['arm'],round(row['tokens_per_second'],3),row['recurrent_forwards'],round(row['rows_per_decode_token'],3),row['coda_rows'],round(row['mean_request_steps'],3))
print(json.dumps(comparisons,indent=2))
