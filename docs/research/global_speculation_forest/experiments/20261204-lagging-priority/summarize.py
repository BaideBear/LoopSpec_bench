"""Audit the predeclared progress-weighted global residency experiment."""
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
assert len(audit(paths[0]))==8
packets=[read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets]==[64,32,8]
for key in ('code_commit','model','gpu_uuid','tokens','inputs_sha256'):
    assert len({p[key] for p in packets})==1
assert all(p['tokens']==128 and not p['readout_comparison'] for p in packets)
assert all(p['input_ids']==packets[0]['input_ids'][:p['batch']] for p in packets)
assert all(p['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena'] for p in packets)
assert read_json(ROOT/'status.json')['returncode']==0
assert read_json(ROOT/'queue-status.json')['stage']=='complete'
b=read_json(ROOT/'backup.json');assert b['readback_verified'] and b['sha256']==b['readback_sha256']
rows,changes=[],[]
for path,p in zip(paths[1:],packets):
    r=audit(path);assert len(r)==8;rows.extend(r)
    assert all(a['draft_readout']['backend']=='legacy' for a in p['arms'].values())
    old,local,new=[p['arms'][key] for key in ('load_joint16_ouro','load_joint16local_ouro','load_joint16_lagging_ouro')]
    d=new['timing']['forest']['lagging_priority']
    controls={key:p['arms'][key]['tokens_per_second'] for key in ('wavefront','loopspec_dual','loopcache1','loopfill16')}
    strongest=max(controls,key=controls.get)
    changes.append(dict(batch=p['batch'],old_tps=old['tokens_per_second'],local_tps=local['tokens_per_second'],new_tps=new['tokens_per_second'],
        ratio_vs_old=new['tokens_per_second']/old['tokens_per_second'],ratio_vs_local=new['tokens_per_second']/local['tokens_per_second'],
        old_core=old['timing']['recurrent_forwards'],local_core=local['timing']['recurrent_forwards'],new_core=new['timing']['recurrent_forwards'],
        old_rows=old['timing']['loop_rows_per_decoded_token'],local_rows=local['timing']['loop_rows_per_decoded_token'],new_rows=new['timing']['loop_rows_per_decoded_token'],
        per_request_work_equal=old['timing']['forest']['work']==new['timing']['forest']['work'],
        sampled_keeps_equal=[(e['step'],e['kept'],e['cutoff'],e['per_request']) for e in old['timing']['forest']['pruning']['trace']]==[(e['step'],e['kept'],e['cutoff'],e['per_request']) for e in new['timing']['forest']['pruning']['trace']],
        zero_sampled_cutoffs=sum(e['cutoff']==0 for e in new['timing']['forest']['pruning']['trace']),
        **d,best_control=strongest,best_control_tps=controls[strongest],clears_selected_controls=new['tokens_per_second']>controls[strongest]))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=24,short_validation_arms=8,
    all_outputs_match_shared_ar=True,same_physical_arena=True,legacy_readout=True,changes=changes,
    formal_mixed64_cells=0,goal_complete=False,full_baseline_sota_coverage=False,
    sources={p.name:sha256_file(p) for p in paths},scope='Diverse16 development; B64 repeats 16 inputs four times'),indent=2)+'\n')
fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
labels={'load_joint16_ouro':'Raw global','load_joint16local_ouro':'Equal quota','load_joint16_lagging_ouro':'Progress-weighted global','loopcache1':'LoopCache M1','loopfill16':'LoopFill N16'}
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual core rows / decoded token')):
    for key,label in labels.items():
        ax.plot((8,32,64),[next(r[field] for r in rows if r['batch']==n and r['arm']==key) for n in (8,32,64)],'o-',label=label)
    ax.set_xscale('log',base=2);ax.set_xticks((8,32,64),('8','32','64'));ax.set_xlabel('Batch size');ax.set_title(title);ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Ouro-1.4B d1 — online progress × draft path confidence')
fig.savefig(ROOT/'lagging-priority.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["batch"]}</td><td>{r["old_tps"]:.3f}</td><td>{r["local_tps"]:.3f}</td><td>{r["new_tps"]:.3f}</td><td>{(r["ratio_vs_old"]-1)*100:+.2f}%</td><td>{r["old_core"]}→{r["new_core"]}</td><td>{r["old_rows"]:.3f}→{r["new_rows"]:.3f}</td><td>{r["unequal_passes"]}/{r["passes"]}</td><td>{r["downweighted"]}</td></tr>' for r in sorted(changes,key=lambda r:r['batch']))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>在线进度修正的置信度剪枝</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style><h1>在线进度 × draft置信度的跨请求剪枝</h1><p>Ouro-1.4B/d1，独立Diverse16开发输入。24个测速臂与8个短验证臂均匹配同卡共享SGLang AR，无OOM；同一物理arena，各臂只测一次。继续使用legacy读出，不混入融合算子。</p><img src="lagging-priority.png" alt="吞吐、core与每token计算行随batch变化"><div class="scroll"><table><tr><th>B</th><th>原全局tps</th><th>等分tps</th><th>新全局tps</th><th>相对原全局</th><th>core</th><th>行/token</th><th>进度不齐选择次数</th><th>倍率&lt;1候选（含零分）</th></tr>'''+table+'''</table></div><p>本轮三档的core、行数、逐请求work和采样保留量均与原全局规则相同，不能称为已验证的分配收益。多数采样cutoff为0；乘法不会改变零分。倍率&lt;1候选数包含零分，不表示实际排名都下降。</p><p>排名为原始路径置信度乘以当前剩余输出预算相对最大值的比例。预算是max_new_tokens减已提交数，不是未来真实长度；exact root、总预算、复制和草稿深度保持原设置，门槛使用原分数。</p><p>B1倍率恒为1，CPU逐次物理lane/提交/丢弃等价，因此没有重复B1测速。同质历史batch若保持同步，可能不会触发新排序；这里的开发结果不能外推为正式64组或全baseline SOTA。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与实际触发</a> · <a href="backup.json">直传备份回读</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(changes))
