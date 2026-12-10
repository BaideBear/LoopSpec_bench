"""Audit positive-path pausing; report work reductions separately from speed."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
HERE=Path(__file__).resolve().parent
paths=[HERE/'receipts'/f'{i:03d}.json.gz' for i in range(2)]
assert len(audit(paths[0]))==6
rows=audit(paths[1]);assert len(rows)==6
p=read_json(paths[1]);assert (p['model'],p['batch'],p['tokens'])==('ouro-1.4b',64,128)
status=read_json(HERE/'finite-status.json');assert status['stage']=='complete' and status['resident_worker_alive']
backup=read_json(HERE/'terminal-backup.json');assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
controls={}
for label in p['order']:
 arm=p['arms'][label];t=arm['timing'];f=t.get('forest')
 controls[label]=dict(tps=arm['tokens_per_second'],core=t['recurrent_forwards'],rows=t['loop_rows'],rows_per_token=t['loop_rows_per_decoded_token'],
    planning_seconds=f['planning_seconds'] if f else None,competition={k:v for k,v in f.get('competition_pause',{}).items() if k!='trace'} if f else None,
    pause=f.get('zero_pause') if f else None)
 if f and f['config'].get('pause_competition_margin') is not None:
  assert f['competition_pause']['rejected_positive_node_steps']>0 and f['competition_pause']['trace']
with (HERE/'metrics.csv').open('w') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
(HERE/'audit.json').write_text(json.dumps(dict(status='verified',source_commit=p['code_commit'],all_outputs_match_shared_ar=True,short_validation_arms=6,timed_development_arms=6,
 controls=controls,concurrent_gpu6_start=read_json(HERE/'handover.json')['concurrent_gpu6_progress'],concurrent_gpu6_end=status['concurrent_gpu6_progress'],
 formal_mixed64_cells=0,full_baseline_sota_coverage=False,goal_complete=False,
 interpretation='Fewer physical rows, one extra core and modest extra planner time do not establish the cause of the full slowdown. Single-run concurrent-card development study.',
 sources={str(x.relative_to(HERE)):sha256_file(x) for x in paths}),indent=2)+'\n')
labels=['AR','LoopCache M1','Competition global','Raw global','Zero-only global','Competition local']
fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual rows / decoded token')):
 ax.bar(range(6),[r[field] for r in rows],color=['#888','#4e647a','#d08137','#2468ad','#15835a','#c4a06e'])
 ax.set_xticks(range(6),labels,rotation=50,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('Ouro-1.4B B64 — positive competition pause reduces rows but loses throughput')
fig.savefig(HERE/'competition-pause.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{label}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["recurrent_forwards"]}</td><td>{r["rows_per_decode_token"]:.4f}</td></tr>' for label,r in zip(labels,rows))
(HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>竞争路径暂停GPU结果</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.note{background:#fff3df;padding:16px}</style><h1>非零弱路径暂停：更少计算行，吞吐仍下降</h1><p>源码e06d507，GPU7，Ouro-1.4B/d1；B32/16-token六臂触发验证，B64/128-token六臂各一次。全部匹配共享SGLang AR，无OOM。同输入、同物理arena，legacy读出，所有方法预热后统一逻辑空闲槽位顺序。</p><img src="competition-pause.png" alt="竞争暂停与零分暂停、LoopCache的吞吐和实际工作对照"><table><tr><th>方法</th><th>token/s</th><th>core</th><th>实际行/token</th></tr>'''+table+'''</table><p>全局新规则额外暂停1664个正分node-step，保留缓存可恢复；实际行36184，比零分暂停37868少约4.45%，但core由256增至257。规划耗时0.200s，比零分暂停0.149s多约0.051s。新规则827.64，比零分暂停899.16慢约7.96%，也低于LoopCache880.90。以上两项开销不能解释全部差距，尚无完整因果归因。</p><p class="note">原全局792.23仍存在相对近期同工作量点的慢点，原因未定位。不将新规则相对它的差距全部归因于算法。零分暂停本轮略高于LoopCache，只是一次开发输入、有限对手结果，不是正式64组或SOTA资格。GPU6同时运行Huginn正式对照，重叠范围见handover与finite-status；不拼接其他卡旧速度。</p><p>当前不推广竞争margin。下一步优先分离关键路径、实际宽度和调度开销；“保护已投入loop的分支”仍是待验证假设，不把减少行数等同于提速。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="terminal-backup.json">直传回读</a> · <a href="../index.html">全部实验</a></p></html>''')
print(json.dumps(controls))
