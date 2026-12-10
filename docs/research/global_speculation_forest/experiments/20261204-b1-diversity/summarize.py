"""Aggregate B1 development inputs using total tokens / total seconds."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{i:03}.json.gz' for i in range(5)]
state=read_json(ROOT/'status.json')
assert state['stage']=='ready_for_actual_work' and [x['verified_arms'] for x in state['terminal']]==[8]*5
assert len(audit(paths[0]))==8
packets=[read_json(p) for p in paths[1:]]
source=ROOT.parent.parent/'validation-prompts-v1.json';prompts=read_json(source)['prompts'];indices=(1,3,8,9)
controls=('wavefront_quiet_metadata','copyloop_cycle_metadata','loopfill16_quiet_metadata')
rows=[];totals={};per_input={};arenas={};oracle_seconds=0
for p,path,index in zip(packets,paths[1:],indices,strict=True):
    inp=ROOT/f'inputs-offset-{index}.json';frozen=read_json(inp)
    assert frozen['source_first_index']==index and frozen['source_sha256']==sha256_file(source)
    assert frozen['prompts']==prompts[index:]+prompts[:index]
    assert p['inputs_sha256']==sha256_file(inp) and (p['batch'],p['tokens'])==(1,128)
    arenas[str(index)]=p['resident_worker']
    physical,requested=(p['resident_worker'][k] for k in ('physical_arena','requested_arena'))
    assert requested['rows']==80 and all(physical[k]>=requested[k] for k in ('rows','logical_slots'))
    best=max(controls,key=lambda a:p['arms'][a]['tokens_per_second']);rate=p['arms'][best]['tokens_per_second']
    per_input[str(index)]=dict(best_control=best,rate=rate);oracle_seconds+=p['arms'][best]['timing']['batch_seconds']
    for row in audit(path):
        arm=row['arm'];a=p['arms'][arm];t=a['timing']
        total=totals.setdefault(arm,dict(tokens=0,seconds=0,executions=0))
        total['tokens']+=t['output_tokens'];total['seconds']+=t['batch_seconds'];total['executions']+=1
        row.update(source_prompt_index=index,relative_to_best_control_for_this_input=row['tokens_per_second']/rate,
                   input_file_sha256=sha256_file(inp));rows.append(row)
for field in ('model','code_commit','gpu_uuid','tokens'):
    assert len({p[field] for p in packets})==1
for total in totals.values():
    assert total['tokens']==512 and total['executions']==4
    total['tokens_per_second']=total['tokens']/total['seconds']
best_fixed=max(controls,key=lambda a:totals[a]['tokens_per_second']);fixed_rate=totals[best_fixed]['tokens_per_second']
oracle_rate=512/oracle_seconds
for total in totals.values():
    total.update(relative_to_best_fixed_control=total['tokens_per_second']/fixed_rate,
                 relative_to_hindsight_per_input_oracle=total['tokens_per_second']/oracle_rate)
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
with (ROOT/'aggregate.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=['arm',*next(iter(totals.values()))],lineterminator='\n');w.writeheader()
    w.writerows(dict(arm=a,**r) for a,r in totals.items())
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=32,short_validation_arms=8,
    all_outputs_match_shared_ar=True,selected_indices=indices,aggregation='sum(output_tokens)/sum(batch_seconds)',
    best_fixed_control=best_fixed,aggregate=totals,per_input=per_input,per_input_arenas=arenas,
    arena_scope='Shared by all methods within each input; capacities change across inputs, with reload outside timing',
    scope='Four predeclared Diverse16 inputs; seen in previous development batches; no formal mixed64 claim',
    sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'wavefront_quiet_metadata':'WFD8','copyloop_cycle_metadata':'CopyLoop','loopfill16_quiet_metadata':'LoopFill N16',
    'lowload_n3q0_quiet_metadata':'Static N3 Q0','load_joint16_quiet_metadata':'Online global',
    'load_joint16local_quiet_metadata':'Online local'}
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for a,label in labels.items():
    axes[0].plot(range(4),[next(r['tokens_per_second'] for r in rows if r['arm']==a and r['source_prompt_index']==i)
                         for i in indices],'o-',label=label)
axes[0].set_xticks(range(4),['1: arithmetic','3: Chinese DB','8: logic','9: Chinese story'],rotation=15)
axes[0].set_ylabel('Output tokens / second');axes[0].set_title('Individual development inputs');axes[0].grid(alpha=.2)
axes[0].legend(fontsize=8)
bars=axes[1].barh(list(labels.values()),[totals[a]['tokens_per_second'] for a in labels]);axes[1].invert_yaxis()
axes[1].bar_label(bars,fmt='%.2f',padding=3);axes[1].set_xlim(0,max(totals[a]['tokens_per_second'] for a in labels)*1.15)
axes[1].set_title('512 output tokens / summed seconds');axes[1].grid(axis='x',alpha=.2)
fig.suptitle('Huginn B1: four predeclared development inputs\nSame GPU; arena matched within each input; one timing per method and input')
fig.savefig(ROOT/'b1-diversity.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{a}</td><td>{x['seconds']:.3f}</td><td>{x['tokens_per_second']:.3f}</td><td>{x['relative_to_best_fixed_control']:.3f}</td></tr>" for a,x in totals.items())
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn B1 跨输入确认</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>B1：四条预先选定开发输入</h1><p>索引1/3/8/9分别覆盖计算、中文说明、逻辑题、中文故事。32个测速臂和8个短验证臂均匹配共享AR。
所有方法同卡、每个输入内共用arena、128 token/输入、每臂一次。跨输入时arena按容量需求变化并在计时外重建，具体参数保存在审计文件。
聚合采用输出总量除以总耗时，不平均单题速度或加速比；这里不是跨输入统一arena的正式验收。</p>
<img src="b1-diversity.png" alt="四条B1输入的吞吐及用总耗时计算的整体吞吐">
<table><tr><th>方法</th><th>总秒数</th><th>token/s</th><th>相对最强固定对照</th></tr>'''+table+'''</table>
<p>对照范围为WFD8、CopyLoop、LoopFill N16；没有覆盖全部九个算法。四条输入曾在Diverse16开发批中出现，不是全新测试集。
B1没有跨请求配额转移，全局与等分算法的模型工作一致，小幅速度差不能解释为全局分配收益。完整mixed64验收尚未开始。</p>
<p><a href="README.md">结论与边界</a> · <a href="aggregate.csv">聚合CSV</a> · <a href="metrics.csv">逐输入CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(dict(best_fixed=best_fixed,aggregate=totals),indent=2))
