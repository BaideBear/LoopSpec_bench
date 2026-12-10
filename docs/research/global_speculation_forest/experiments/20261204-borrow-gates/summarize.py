"""Audit the once-per-arm B64 borrowing gates and preserve physical work."""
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
assert state['stage']=='complete' and [r['verified_arms'] for r in state['terminal']]==[8,8]
paths=[ROOT/f'{i:03d}.json.gz' for i in range(2)]
packets=[read_json(p) for p in paths]
assert [(p['batch'],p['tokens']) for p in packets]==[(2,16),(64,128)]
for key in ('code_commit','gpu_uuid','model','inputs_sha256'):
    assert packets[0][key]==packets[1][key]
assert len(audit(paths[0]))==8
r=packets[1];rows=audit(paths[1]);assert len(rows)==8
local='feedback3r816rawlocal_shared_events_quiet_metadata'
base='feedback3r816raw_shared_events_borrow_quiet_metadata'
labels={'wavefront_quiet_metadata':'WFD8',local:'Local N3',base:'Borrow all'}
for mode in ('positive','lagging','lagging_positive'):
    label='feedback3r816raw_shared_events_borrow_'+mode+'_quiet_metadata'
    labels[label]={'positive':'Positive only','lagging':'Lagging only','lagging_positive':'Lagging + positive'}[mode]
    a,b=[r['arms'][x]['timing']['forest']['config'] for x in (base,label)]
    assert {k for k in a if a[k]!=b[k]}=={'borrow_policy'} and b['borrow_policy']==mode
lcfg,bcfg=[r['arms'][x]['timing']['forest']['config'] for x in (local,base)]
assert {k for k in lcfg if lcfg[k]!=bcfg[k]}=={'allocation','reserve_local_budget'}
ar=r['arms']['ar_quiet_metadata']['tokens_per_second'];local_rate=r['arms'][local]['tokens_per_second']
for row in rows:
    t=r['arms'][row['arm']]['timing']
    row.update(same_execution_ar_speedup=row['tokens_per_second']/ar,
               relative_to_local=row['tokens_per_second']/local_rate,
               max_request_steps=max(q['loop_steps'] for q in t['requests']),
               mean_request_steps=t['loop_steps']/r['batch'],
               pruning_seconds=t.get('forest',{}).get('pruning',{}).get('seconds'))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
gates={label:{k:v for k,v in a['timing']['forest']['pruning'].items() if k in ('borrowing_selection','borrowing_gates')}
       for label,a in r['arms'].items() if a['timing'].get('forest',{}).get('config',{}).get('reserve_local_budget')}
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=8,timed_development_arms=8,
    all_outputs_match_shared_ar=True,config_differences_verified=True,
    scope='B64 development only, once per arm; not mixed64 or proof of all-baseline SOTA',
    sources={p.name:sha256_file(p) for p in paths},gates=gates),indent=2)+'\n')
values=[next(x for x in rows if x['arm']==key) for key in labels]
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
for ax,field,title in zip(axes.flat,('tokens_per_second','relative_to_local','recurrent_forwards','rows_per_decode_token'),
                        ('Output tokens / second','Throughput / Local N3','Actual recurrent core calls','Executed rows / decode token')):
    bars=ax.barh(list(labels.values()),[x[field] for x in values],color=['#4c78a8','#59a14f','#f28e2b','#b07aa1','#76b7b2','#e15759'])
    ax.invert_yaxis();ax.set_xlabel(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.bar_label(bars,fmt='%.3f' if field=='relative_to_local' else '%.1f',padding=3,fontsize=8)
    ax.set_xlim(0,max(x[field] for x in values)*1.18)
fig.suptitle('Huginn B64: gate only borrowed candidates (same metadata executor)\nDiverse16 development prompts; 128 tokens/request; once per arm')
fig.savefig(ROOT/'b64-controls.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{row['arm']}</td><td>{row['tokens_per_second']:.3f}</td><td>{row['same_execution_ar_speedup']:.3f}</td><td>{row['relative_to_local']:.3f}</td><td>{row['recurrent_forwards']}</td><td>{row['rows_per_decode_token']:.3f}</td></tr>" for row in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn B64 借用条件对照</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn B64：按在线进度与路径分数限制借用</h1><p>八臂短验证与八臂 B64 开发测速全部匹配同卡共享 AR。
所有算法对照使用相同 metadata 执行优化；每臂一次，不是正式 mixed64 验收。</p>
<img src="b64-controls.png" alt="B64各策略吞吐、相对逐请求速度、实际core与计算行">
<table><tr><th>方法</th><th>token/s</th><th>× metadata AR</th><th>× Local N3</th><th>实际 core 次数</th><th>每token计算行</th></tr>'''+table+'''</table>
<p>lagging 使用当前最大剩余输出预算，不能预知未来 EOS 或最终最长请求。
positive 只限制借用候选；每个请求自己的 Top-N3 不受新增条件影响。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="../index.html">全部报告</a></p></html>''')
for row in rows:print(row['arm'],round(row['tokens_per_second'],3),row['recurrent_forwards'],round(row['rows_per_decode_token'],3),round(row['mean_request_steps'],3))
print(json.dumps(gates,indent=2))
