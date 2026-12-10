"""Audit same-card readout pairs; never extrapolate operator speed to model SOTA."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{i:03d}.json.gz' for i in range(4)]
assert len(audit(paths[0]))==9
packets=[read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets]==[64,8,1]
for key in ('code_commit','model','gpu_uuid','tokens','inputs_sha256'):
    assert len({p[key] for p in packets})==1
assert all(p['readout_comparison'] and p['tokens']==128 for p in packets)
assert all(p['input_ids']==packets[0]['input_ids'][:p['batch']] for p in packets)
assert all(p['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena'] for p in packets)
assert read_json(ROOT/'status.json')['returncode']==0
assert read_json(ROOT/'queue-status.json')['stage']=='complete'
backup=read_json(ROOT/'backup.json');assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
rows,changes,coverage=[],[],[]
bases=('loopfill16','load_joint16_ouro','load_joint16local_ouro')
for path,p in zip(paths[1:],packets):
    audited=audit(path);assert len(audited)==9
    for row in audited:
        record=p['arms'][row['arm']]
        row.update(draft_readout_backend=record['draft_readout']['backend'],
                   fused_readout_calls=record['draft_readout']['calls'],
                   fused_readout_rows=record['draft_readout']['rows'])
    rows.extend(audited)
    for base in bases:
        old,new=(p['arms'][base+'/'+mode] for mode in ('legacy','fused'))
        assert old['draft_readout']['calls']==0 and new['draft_readout']['calls']>0
        changes.append(dict(batch=p['batch'],method=base,old_tps=old['tokens_per_second'],new_tps=new['tokens_per_second'],
            throughput_ratio=new['tokens_per_second']/old['tokens_per_second'],fused_calls=new['draft_readout']['calls'],
            fused_rows=new['draft_readout']['rows'],old_core=old['timing']['recurrent_forwards'],new_core=new['timing']['recurrent_forwards'],
            old_rows=old['timing']['loop_rows_per_decoded_token'],new_rows=new['timing']['loop_rows_per_decoded_token']))
    controls={name:p['arms'][name]['tokens_per_second'] for name in ('copyloop','loopcache1','loopfill16/fused')}
    forests={name:p['arms'][name+'/fused']['tokens_per_second'] for name in bases[1:]}
    best_control=max(controls,key=controls.get)
    coverage.append(dict(batch=p['batch'],best_measured_control=best_control,control_tps=controls[best_control],
        forests=forests,clears_selected_controls=max(forests.values())>controls[best_control]))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
with (ROOT/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(changes[0]),lineterminator='\n');w.writeheader();w.writerows(changes)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=27,short_validation_arms=9,
    all_outputs_match_shared_ar=True,same_physical_arena=True,changes=changes,selected_control_comparison=coverage,
    formal_mixed64_cells=0,full_baseline_sota_coverage=False,goal_complete=False,
    general_legacy_equivalence=False,known_numerical_gaps='../20261204-readout-regressions/witnesses.json',
    order='legacy_then_fused_once',counter_scope='fused_hook_only_legacy_unknown',
    sources={p.name:sha256_file(p) for p in paths},scope='Diverse16 development only; B64 repeats 16 prompts four times'),indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
labels={'loopfill16':'LoopFill N16','load_joint16_ouro':'Forest global','load_joint16local_ouro':'Forest local'}
colors={'loopfill16':'#a85530','load_joint16_ouro':'#2468ad','load_joint16local_ouro':'#15835a'}
for base in bases:
    items=sorted((r for r in changes if r['method']==base),key=lambda r:r['batch'])
    for field,style,mode in (('old_tps','--','legacy'),('new_tps','-','fused')):
        axes[0].plot([r['batch'] for r in items],[r[field] for r in items],'o'+style,color=colors[base],label=labels[base]+' '+mode)
    axes[1].plot([r['batch'] for r in items],[(r['throughput_ratio']-1)*100 for r in items],'o-',color=colors[base],label=labels[base])
axes[0].plot((1,8,64),[next(r['tokens_per_second'] for r in rows if r['batch']==b and r['arm']=='loopcache1') for b in (1,8,64)],'s:',color='#23262b',label='LoopCache M1 (shared)')
axes[0].set_yscale('log');axes[0].set_ylabel('Output tokens / second (log)')
axes[1].axhline(0,color='#999',linewidth=1);axes[1].set_ylabel('Fused / legacy throughput change (%)')
for ax in axes:
    ax.set_xscale('log',base=2);ax.set_xticks((1,8,64),('1','8','64'));ax.set_xlabel('Batch size');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Ouro-1.4B d1 — common fused readout, development inputs')
fig.savefig(ROOT/'fused-readout-model.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["batch"]}</td><td>{labels[r["method"]]}</td><td>{r["old_tps"]:.3f}</td><td>{r["new_tps"]:.3f}</td><td>{(r["throughput_ratio"]-1)*100:+.2f}%</td><td>{r["fused_calls"]}</td><td>{r["old_core"]}→{r["new_core"]}</td><td>{r["old_rows"]:.3f}→{r["new_rows"]:.3f}</td></tr>' for r in sorted(changes,key=lambda r:(r['batch'],r['method'])))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>共同读出融合端到端开发对照</title><style>body{font:16px system-ui;max-width:1320px;margin:32px auto;padding:20px;line-height:1.6;color:#243040}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.note{background:#eef4fa;padding:16px;border-radius:8px}.scroll{overflow:auto}</style><h1>读出融合在真实模型中的收益</h1><p class="note">Ouro-1.4B / d1；B=1、8、64，独立Diverse16开发输入，每方法变体一次；同卡、同输入、同物理arena、每档一次共同SGLang AR。27个测速臂和9个短验证臂全部匹配AR。仅实际用Top-2的方法配对，其余对照共享一次。</p><img src="fused-readout-model.png" alt="原读出与融合读出的端到端吞吐及配对变化"><div class="scroll"><table><tr><th>Batch</th><th>方法</th><th>原token/s</th><th>融合token/s</th><th>变化</th><th>实际融合调用</th><th>core</th><th>行/token</th></tr>'''+table+'''</table></div><p>额外边界复核已发现概率下溢/舍入并列及-inf块问题，见<a href="../20261204-readout-regressions/README.md">反例证据</a>；本候选不切入正式64组。legacy总先跑、fused后跑，仅fused计数，单次差距不能分离顺序与包装开销。legacy的calls=0只表示没有fused hook调用。</p><p>所有Top-2方法采用同一融合实现。kernel保留完整词表分母、target argmax、采样与比较logits路径。收益若同时出现在LoopFill和Forest，应归因于共同执行底座，不能据此声称跨请求分配优于等分。</p><p>这些不是正式冻结64组结果，且未包含全部九个对手；B64将16条开发输入重复四次，不同B使用前缀。单次计时没有置信区间。算子3.30×不可直接外推为模型加速比。</p><p><a href="metrics.csv">全部CSV</a> · <a href="paired.csv">配对CSV</a> · <a href="audit.json">审计与选中对手比较</a> · <a href="backup.json">直传备份校验</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(dict(changes=changes,coverage=coverage)))
