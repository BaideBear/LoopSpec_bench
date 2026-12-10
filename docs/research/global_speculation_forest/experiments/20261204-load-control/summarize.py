"""Audit online budget transitions and expose unexercised tail conditions."""
import csv,json,math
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
assert state['stage']=='complete' and [r['verified_arms'] for r in state['terminal']]==[10]*5
assert len(audit(paths[0]))==10
packets=[read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets]==[64,1,2,4]
assert all(p['tokens']==128 for p in packets)
for field in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
    assert len({p[field] for p in packets})==1
assert all(p['input_ids']==packets[0]['input_ids'][:p['batch']] for p in packets[1:])
assert all(p['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena'] for p in packets)
rows=[];rankings={};transitions={}
for p,path in zip(packets,paths[1:],strict=True):
    arms=p['arms'];batch=p['batch']
    names=('wavefront_quiet_metadata','copyloop_cycle_metadata','loopfill16_quiet_metadata')
    best=max(names,key=lambda n:arms[n]['tokens_per_second']);rate=arms[best]['tokens_per_second']
    rankings[str(batch)]=dict(best_measured_control=best,rate=rate,
        global_ratio=arms['load_joint16_quiet_metadata']['tokens_per_second']/rate,
        local_ratio=arms['load_joint16local_quiet_metadata']['tokens_per_second']/rate)
    transitions[str(batch)]={}
    for row in audit(path):
        a=arms[row['arm']];t=a['timing'];f=t.get('forest');load=f.get('load_control') if f else None
        suffix=f['suffix'].values() if f else []
        row.update(relative_to_best_measured_control=row['tokens_per_second']/rate,
            same_execution_ar_speedup=row['tokens_per_second']/arms['ar_quiet_metadata']['tokens_per_second'],
            core_metadata_stages=t['recurrent_forwards']-a['quiet_execution']['mapping_shifts'],
            decode_coda_rows=a['physical_readout']['coda_rows'],
            suffix_queries=sum(x['queries'] for x in suffix) if f else None,
            suffix_created=sum(x['created'] for x in suffix) if f else None,
            suffix_matched_progress=sum(x['matched_progress'] for x in suffix) if f else None,
            suffix_executed=sum(x['executed'] for x in suffix) if f else None,
            suffix_enabled_prepares=load['suffix_enabled_prepares'] if load else None,
            suffix_enabled_fraction=load['suffix_enabled_prepares']/load['logical_prepares'] if load else None,
            minimum_active=min(x['active'] for x in load['transitions']) if load else None)
        if load:transitions[str(batch)][row['arm']]=load
        rows.append(row)
    if batch==64:
        original=arms['lowload_n3q0_quiet_metadata']
        for label in ('load_floor16_quiet_metadata','load_copy2_quiet_metadata','load_joint16_quiet_metadata'):
            a=arms[label]
            for field in ('loop_rows','loop_steps','recurrent_forwards','max_width'):
                assert original['timing'][field]==a['timing'][field]
            assert original['physical_readout']==a['physical_readout']
            assert a['timing']['forest']['load_control']['suffix_enabled_prepares']==0
            assert sum(x['queries'] for x in a['timing']['forest']['suffix'].values())==0
with (ROOT/'metrics.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=10,
    timed_development_arms=40,all_outputs_match_shared_ar=True,rankings=rankings,load_transitions=transitions,
    b64_suffix_gate_exercised=False,b64_global_variants_model_work_matches_static_control=True,
    scope='B1/B2/B4/B64 development only; not frozen mixed64 or all-baseline SOTA',
    sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'wavefront_quiet_metadata':'WFD8','copyloop_cycle_metadata':'CopyLoop',
    'loopfill16_quiet_metadata':'LoopFill N16','lowload_n3q0_quiet_metadata':'Static N3 Q0',
    'load_joint16_quiet_metadata':'Online global','load_joint16local_quiet_metadata':'Online local'}
bands=(1,2,4,8,16,32,64)
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
for ax,field,title in zip(axes.flat,('tokens_per_second','relative_to_best_measured_control',
                                   'rows_per_decode_token','suffix_enabled_fraction'),
                          ('Output tokens / second','Relative to strongest of three controls',
                           'Actual rows / decoded token','Fraction of logical steps with copying enabled')):
    for label,name in labels.items():
        if field=='suffix_enabled_fraction' and not label.startswith('load_'):continue
        values=[]
        for b in bands:
            x=next((x for x in rows if x['batch']==b and x['arm']==label),None)
            values.append(x[field] if x and x[field] is not None else math.nan)
        ax.plot(bands,values,'o-',label=name,markersize=5)
    ax.set_xscale('log',base=2);ax.set_xticks(bands,[str(x) for x in bands]);ax.set_xlabel('Batch size')
    ax.set_title(title);ax.grid(alpha=.2)
    if field=='relative_to_best_measured_control':ax.axhline(1,color='black',ls='--',lw=1)
axes[0,0].legend(fontsize=8);axes[1,1].set_ylim(-.05,1.05)
fig.suptitle('Huginn online capacity / copy gating\nB8/16/32 unmeasured; B64 copying never activated; one timing per arm')
fig.savefig(ROOT/'load-control-bands.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['batch']}</td><td>{r['arm']}</td><td>{r['tokens_per_second']:.3f}</td><td>{r['relative_to_best_measured_control']:.3f}</td><td>{r['recurrent_forwards']}</td><td>{r['suffix_enabled_prepares'] if r['suffix_enabled_prepares'] is not None else '—'}</td></tr>" for r in sorted(rows,key=lambda r:r['batch']))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>在线候选预算与复制门控</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}.note{background:#fff4d7;padding:16px}</style>
<h1>在线预算下限与活跃数复制门控</h1>
<p>规则：候选总预算 max(3A,16)，仅 A≤2 开启 Q=4；每请求精确根另保留。
40 个开发测速臂与 10 个短验证臂全部匹配共享 AR。B1/2/4/64 每臂一次，128 token/请求。</p>
<p class="note">B64 的活跃请求数最低为4，复制门控未触发。全局各消融与静态N3对照的实际模型工作一致，不能把小幅耗时差异解释成尾部复制收益。B2/B4仍落后于本轮最强LoopFill；完整目标未完成。</p>
<img src="load-control-bands.png" alt="四个已测batch档位的吞吐、对照比例、真实计算行与复制开启比例；中间未测档位断开">
<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对本轮最强对照</th><th>实际 core</th><th>复制开启逻辑步</th></tr>'''+table+'''</table>
<p>对照为WFD8、CopyLoop、LoopFill N16，未覆盖全部九个方法。所有臂同卡同物理arena。
B1/2/4取Diverse16前缀，B64重复四份Diverse16；各B输入不同，不能把曲线只归因于batch变化。
耗时包含prefill；图中B8/16/32为空档，未插值。全局与等分优势尚不稳定；这不是正式mixed64验收。</p>
<p><a href="README.md">结论与范围</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">工作与切换审计</a> · <a href="backup.json">直传备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(rankings,indent=2))
