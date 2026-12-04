"""Audit the separately frozen lower-batch extension without reusing B64 rates."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from scripts.audit_forest_probe import audit
from bench.recurrent.matrix import sha256_file
ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{i:03d}.json.gz' for i in range(3)]
packets=[read_json(p) for p in paths]
assert [p['batch'] for p in packets]==[32,8,1]
for field in ('code_commit','model','tokens','gpu_uuid','inputs_sha256'):
    assert len({p[field] for p in packets})==1
assert all(p['tokens']==128 and p['model']=='ouro-1.4b' for p in packets)
assert all(p['input_ids']==packets[0]['input_ids'][:p['batch']] for p in packets)
assert all(p['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena'] for p in packets)
assert read_json(ROOT/'queue-status.json')['stage']=='complete' and read_json(ROOT/'status.json')['returncode']==0
b=read_json(ROOT/'backup.json');assert b['sha256']==b['readback_sha256'] and b['readback_verified']
rows,changes=[],[]
for path,p in zip(paths,packets):
    r=audit(path);assert len(r)==7;rows.extend(r)
    controls={key:p['arms'][key]['tokens_per_second'] for key in ('loopcache1','loopfill16')}
    strongest=max(controls,key=controls.get)
    for base in ('load_joint16','load_joint16local'):
        old,new=[p['arms'][key] for key in (base+'_ouro',base+'_positive_ouro')]
        before,after=[a['timing']['forest'] for a in (old,new)]
        assert dict(before['config'],min_confidence=1e-12)==after['config']
        assert before['candidate_options']==after['candidate_options']
        changes.append(dict(batch=p['batch'],allocation=before['config']['allocation'],old_tps=old['tokens_per_second'],new_tps=new['tokens_per_second'],
            ratio=new['tokens_per_second']/old['tokens_per_second'],old_core=old['timing']['recurrent_forwards'],new_core=new['timing']['recurrent_forwards'],
            old_rows=old['timing']['loop_rows_per_decoded_token'],new_rows=new['timing']['loop_rows_per_decoded_token'],
            best_control=strongest,best_control_tps=controls[strongest],ratio_vs_control=new['tokens_per_second']/controls[strongest]))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=21,no_repeated_b64=True,no_repeated_smoke=True,
    all_outputs_match_shared_ar=True,same_physical_arena=True,changes=changes,goal_complete=False,formal_mixed64_cells=0,
    b64_standalone_different_physical_arena=True,scope='Independent development only; no full-baseline SOTA',
    sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'load_joint16_ouro':'Raw global','load_joint16_positive_ouro':'Positive global','load_joint16local_ouro':'Raw equal quota','load_joint16local_positive_ouro':'Positive equal quota','loopcache1':'LoopCache M1','loopfill16':'LoopFill N16'}
fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual core rows / decoded token')):
    for key,label in labels.items():
        ax.plot((1,8,32),[next(r[field] for r in rows if r['batch']==n and r['arm']==key) for n in (1,8,32)],'o-',label=label)
    ax.set_xscale('log',base=2);ax.set_xticks((1,8,32),('1','8','32'));ax.set_xlabel('Batch size');ax.set_title(title);ax.grid(alpha=.2)
axes[0].legend(fontsize=7);fig.suptitle('Ouro positive-confidence extension — less work per token, more core steps')
fig.savefig(ROOT/'positive-extension.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["batch"]}</td><td>{r["allocation"]}</td><td>{r["old_tps"]:.3f}</td><td>{r["new_tps"]:.3f}</td><td>{(r["ratio"]-1)*100:+.2f}%</td><td>{r["old_core"]}→{r["new_core"]}</td><td>{r["old_rows"]:.3f}→{r["new_rows"]:.3f}</td></tr>' for r in sorted(changes,key=lambda r:r['batch']))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ouro正阈值的低中batch扩展</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}</style><h1>删掉零分候选：低中batch减少行数，仍然变慢</h1><p>Ouro-1.4B/d1，独立开发输入，B32/8/1各方法一次，21臂全部匹配共同SGLang AR，无OOM，同GPU6同物理arena。没有重测B64或B2短验证，未启用融合读出，未重新校准。</p><img src="positive-extension.png" alt="正阈值对吞吐、core与计算行的影响"><table><tr><th>B</th><th>分配</th><th>原tps</th><th>正阈值tps</th><th>变化</th><th>core</th><th>行/token</th></tr>'''+table+'''</table><p>三档均未超过本次强对照。B1全局行/token从11.717降到6.362，core却从128增至136，吞吐下降约5.4%。B32/8也因更多core抵消减行收益。不能把B64单点结果扩展成全档位策略。</p><p>B64独立探测使用另一套物理arena，保留其<a href="../20261204-positive-ouro-b64/report.html">独立报告</a>，不将绝对速度拼接为同arena曲线。下一项可验证假设是暂停零分候选而保留有界状态，以检查后续恢复是否能减少硬删除造成的额外core；本报告尚未验证该假设。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直传备份回读</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(changes))
