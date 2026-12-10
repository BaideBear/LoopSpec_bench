"""Audit the canonical-placement shadow/head factorial and export scoped plots."""
import csv,json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
paths=[ROOT/'receipts'/f'{i:03d}.json.gz' for i in range(2)]
assert len(audit(paths[0]))==6
p=read_json(paths[1]);rows=audit(paths[1]);assert len(rows)==6
assert (p['model'],p['batch'],p['tokens'])==('ouro-1.4b',64,128)
assert read_json(ROOT/'receipts/status.json')['stage']=='complete'
assert read_json(ROOT/'status.json')['returncode']==0
backup=read_json(ROOT/'backup.json');assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
placements=[a['allocator_placement'] for a in p['arms'].values()]
assert len({(v['slots'],v['after_sha256']) for v in placements})==1
controls={}
for key in p['order']:
 a=p['arms'][key];t=a['timing'];f=t.get('forest')
 if not f:continue
 gates={}
 for by_depth in f.get('readout_gates',{}).values():
  for depth,counts in by_depth.items():
   gates.setdefault(depth,Counter()).update(counts)
 controls[key]=dict(tokens_per_second=a['tokens_per_second'],core=t['recurrent_forwards'],rows_per_token=t['loop_rows_per_decoded_token'],
  readout_gates={k:dict(v) for k,v in gates.items()},zero_pause=f.get('zero_pause'),config=f['config'])
raw=controls['load_joint16_ouro']
for key,c in controls.items():
 expected=dict(raw['config'])
 if 'pausezero' in key:expected['pause_zero_min_active']=32
 if 'conditional08' in key:expected['skip_feedback_confidence']=.8
 assert c['config']==expected
 if 'conditional08' in key:assert sum(x['skipped'] for x in c['readout_gates'].values())>0
with (ROOT/'metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',source_commit=p['code_commit'],timed_development_arms=6,short_validation_arms=6,
 all_outputs_match_shared_ar=True,canonical_slots=placements[0]['slots'],canonical_sha256=placements[0]['after_sha256'],controls=controls,
 formal_mixed64_cells=0,full_baseline_sota_coverage=False,goal_complete=False,
 timing_quality_notes=['Raw-global slow decode remains after canonical slot placement; its cause is unknown.','One execution per arm and fixed order; no uncertainty estimate or causal timing attribution.','Development inputs only; not frozen64 confirmation.'],
 sources={str(x.relative_to(ROOT)):sha256_file(x) for x in paths}),indent=2)+'\n')
labels=['AR','LoopCache M1','Pause + head gate','Raw global','Head gate only','Pause only']
fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual rows / decoded token')):
 ax.bar(range(len(rows)),[r[field] for r in rows],color=['#888','#4e647a','#15835a','#2468ad','#9c663b','#72a2cd'])
 ax.set_xticks(range(len(rows)),labels,rotation=50,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('Ouro-1.4B d1 B64 — shadow / confidence head gate; canonical free slots')
fig.savefig(ROOT/'shadow-head.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{label}</td><td>{row["tokens_per_second"]:.3f}</td><td>{row["recurrent_forwards"]}</td><td>{row["rows_per_decode_token"]:.4f}</td></tr>' for label,row in zip(labels,rows))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>暂停与置信度读出门控</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}.note{background:#fff3df;padding:16px;border-radius:8px}</style><h1>置信度读出门控优于组合，但仍低于LoopCache</h1><p>源码aaa763d；Ouro-1.4B/d1。B32/16-token六臂验证，B64/128-token六臂各一次，全部匹配共享SGLang AR，无OOM。独立开发输入，同GPU6、同物理arena；计时前统一完整空闲逻辑槽位顺序，六臂SHA一致。</p><p class="note">原全局764.32 token/s仍明显偏慢。统一槽位顺序以及将新组合放在首个Forest位置后，现象仍在，不能将旧慢点归因于槽位顺序、运行位置或全部归因于算法收益。原因未定位，保留结果，不重测挑值。</p><img src="shadow-head.png" alt="置信度门控与暂停的六臂对照"><table><tr><th>方法</th><th>token/s</th><th>core</th><th>实际行/token</th></tr>'''+table+'''</table><p>单独门控R2跳过5464/10416、R3跳过5956/9196个候选读出；R1不跳过，共约36%的draft读出被省略。target仍完整验证。组合也实际跳过了读出并恢复暂停状态，但吞吐未超过单独门控。</p><p>单独门控891.54、组合870.56，均低于LoopCache M1的922.52。未达SOTA，不把本开发结果当成固定64组验收；下一项用原冻结B64九组及全部九个baseline确认迁移收益。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与门控计数</a> · <a href="backup.json">直传回读备份</a> · <a href="../index.html">全部实验</a></p></html>''')
print(json.dumps({k:{'tps':v['tokens_per_second'],'gates':v['readout_gates']} for k,v in controls.items()}))
