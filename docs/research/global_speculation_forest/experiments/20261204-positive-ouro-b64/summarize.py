"""One high-batch, near-zero-confidence transfer test; not a SOTA claim."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
assert len(audit(ROOT/'000.json.gz'))==6
p=read_json(ROOT/'001.json.gz');assert (p['model'],p['batch'],p['tokens'])==('ouro-1.4b',64,128)
assert read_json(ROOT/'queue-status.json')['stage']=='complete' and read_json(ROOT/'status.json')['returncode']==0
b=read_json(ROOT/'backup.json');assert b['sha256']==b['readback_sha256'] and b['readback_verified']
rows=audit(ROOT/'001.json.gz');assert len(rows)==6
changes=[]
for base in ('load_joint16','load_joint16local'):
    old,new=[p['arms'][key] for key in (base+'_ouro',base+'_positive_ouro')]
    before,after=[r['timing']['forest'] for r in (old,new)]
    assert dict(before['config'],min_confidence=1e-12)==after['config']
    assert before['candidate_options']==after['candidate_options']
    changes.append(dict(allocation=before['config']['allocation'],old_tps=old['tokens_per_second'],new_tps=new['tokens_per_second'],
        ratio=new['tokens_per_second']/old['tokens_per_second'],old_core=old['timing']['recurrent_forwards'],new_core=new['timing']['recurrent_forwards'],
        old_rows=old['timing']['loop_rows_per_decoded_token'],new_rows=new['timing']['loop_rows_per_decoded_token'],
        old_discarded_cells=sum(w['discarded'] for w in before['work'].values()),new_discarded_cells=sum(w['discarded'] for w in after['work'].values()),
        loopcache_tps=p['arms']['loopcache1']['tokens_per_second'],ratio_vs_loopcache=new['tokens_per_second']/p['arms']['loopcache1']['tokens_per_second']))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=6,short_validation_arms=6,changes=changes,
    all_outputs_match_shared_ar=True,formal_mixed64_cells=0,goal_complete=False,full_baseline_sota_coverage=False,
    cpu_validation='Reused 38 checks for unchanged ea0590d; new GPU model/method smoke passed',
    scope='One independent Diverse16 B64 development group, 16 prompts repeated four times',
    sources={name:sha256_file(ROOT/name) for name in ('000.json.gz','001.json.gz')}),indent=2)+'\n')
fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
labels=['AR','LoopCache M1','Global','Equal quota','Global >0','Equal quota >0']
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual core rows / decoded token')):
    ax.bar(range(len(rows)),[r[field] for r in rows],color=['#777','#4e647a','#2468ad','#63a4dc','#15835a','#87b895'])
    ax.set_xticks(range(len(rows)),labels,rotation=45,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('Ouro-1.4B d1 B64 — prune zero-confidence paths, one execution per arm')
fig.savefig(ROOT/'positive-ouro-b64.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["allocation"]}</td><td>{r["old_tps"]:.3f}</td><td>{r["new_tps"]:.3f}</td><td>{(r["ratio"]-1)*100:+.2f}%</td><td>{r["old_core"]}→{r["new_core"]}</td><td>{r["old_rows"]:.3f}→{r["new_rows"]:.3f}</td><td>{(r["ratio_vs_loopcache"]-1)*100:+.2f}%</td></tr>' for r in changes)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ouro B64正置信度剪枝</title><style>body{font:16px system-ui;max-width:1350px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}</style><h1>Ouro B64：删除零分候选的有界诊断</h1><p>同卡GPU6、同输入、同物理arena、每臂一次，共享全深度SGLang AR。6个测速臂及6个短验证臂均匹配AR，无OOM。完整分母与原legacy读出保持原设置；仅路径阈值0→1e-12。</p><img src="positive-ouro-b64.png" alt="删除零分候选前后的吞吐、core与计算行"><table><tr><th>分配</th><th>原tps</th><th>正阈值tps</th><th>变化</th><th>core</th><th>行/token</th><th>相对LoopCache</th></tr>'''+table+'''</table><p>全局版减少约6.5%的行/token，core增加3次，吞吐提高约6.6%；同轮略高于LoopCache M1约1.3%。等分版虽也减少行数，却未提高吞吐。不能仅凭行数判断GPU时间，也不能把单次1.3%的差距认定为SOTA。</p><p>这是Ouro新增诊断；此前正阈值GPU实验针对Huginn。不是正式64组，没有全九baseline。相同源码的38项CPU检查直接复用，不重复执行；新增GPU短验证已通过。后续扩展另行冻结，不重测此B64点。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直传备份回读</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(changes))
