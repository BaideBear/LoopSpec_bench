"""Audit retained zero-confidence shadows and flag limited timing attribution."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{i:03d}.json.gz' for i in range(2)]
assert len(audit(paths[0]))==7
p=read_json(paths[1]);assert (p['model'],p['batch'],p['tokens'])==('ouro-1.4b',64,128)
assert read_json(ROOT/'queue-status.json')['stage']=='complete' and read_json(ROOT/'status.json')['returncode']==0
backup=read_json(ROOT/'backup.json');assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
rows=audit(paths[1]);assert len(rows)==7
changes=[]
for base in ('load_joint16','load_joint16local'):
    old,new=[p['arms'][key] for key in (base+'_ouro',base+'_pausezero_ouro')]
    before,after=[a['timing']['forest'] for a in (old,new)]
    assert dict(before['config'],pause_zero_min_active=32)==after['config']
    assert before['candidate_options']==after['candidate_options']
    state=after['zero_pause'];assert state['active_steps']>0 and state['paused_cells']>0 and state['resume_progress']>0
    changes.append(dict(allocation=before['config']['allocation'],old_tps=old['tokens_per_second'],new_tps=new['tokens_per_second'],
        ratio=new['tokens_per_second']/old['tokens_per_second'],old_core=old['timing']['recurrent_forwards'],new_core=new['timing']['recurrent_forwards'],
        old_rows=old['timing']['loop_rows_per_decoded_token'],new_rows=new['timing']['loop_rows_per_decoded_token'],
        **state,loopcache_tps=p['arms']['loopcache1']['tokens_per_second'],ratio_vs_loopcache=new['tokens_per_second']/p['arms']['loopcache1']['tokens_per_second'],
        timing_attribution_limited=base=='load_joint16'))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=7,short_validation_arms=7,
    short_validation_batch=32,short_validation_tokens=16,all_outputs_match_shared_ar=True,changes=changes,
    goal_complete=False,formal_mixed64_cells=0,full_baseline_sota_coverage=False,
    timing_quality_notes=['Raw global decode is slower than nearby same-work studies; cause not identified. Do not attribute all relative gain to the policy.','Initial free-slot order was not canonicalized or recorded in this protocol.','Resume totals mix confidence recovery, reroot and load-threshold release; cached depth is not final committed benefit.'],
    sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
labels=['AR','LoopCache M1','Raw global','Raw local','Pause global','Pause local','Hard-prune global']
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual core rows / decoded token')):
    ax.bar(range(len(rows)),[r[field] for r in rows],color=['#888','#4e647a','#2468ad','#72a2cd','#15835a','#8dbca8','#b9854b'])
    ax.set_xticks(range(len(rows)),labels,rotation=50,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('Ouro-1.4B d1 B64 — bounded zero-score pause; raw-global timing needs caution')
fig.savefig(ROOT/'zero-pause.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["allocation"]}</td><td>{r["old_tps"]:.3f}</td><td>{r["new_tps"]:.3f}</td><td>{r["old_core"]}→{r["new_core"]}</td><td>{r["old_rows"]:.3f}→{r["new_rows"]:.3f}</td><td>{r["paused_cells"]}</td><td>{r["resumed_nodes"]}</td><td>{r["resume_progress"]}</td></tr>' for r in changes)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>有界零分暂停的GPU验证</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}.note{background:#fff3df;padding:16px;border-radius:8px}</style><h1>保留状态暂停分支：少算且没有增加core，但仍慢于LoopCache</h1><p>源码4c358fd，B32/16-token七臂触发验证、B64/128-token七臂测速，全部匹配共同SGLang AR，无OOM。独立开发输入，每臂一次，同GPU6同物理arena。</p><p class="note">原全局对照742.89 token/s与近期相同工作量点偏离明显，原因未定位。TTFT约0.176s与其他臂接近，额外耗时位于decode。不可把暂停版相对它的全部约18.5%差距归因于算法。起始空闲槽位顺序当时未统一，不能据此断定慢点原因。</p><img src="zero-pause.png" alt="暂停、硬删除、原控制的吞吐与实际计算"><table><tr><th>分配</th><th>原tps</th><th>暂停tps</th><th>core</th><th>行/token</th><th>暂停cell次</th><th>恢复次</th><th>恢复时缓存loop</th></tr>'''+table+'''</table><p>全局减少约5.2%的实际行/token，core保持256；硬删除对照为259次core。实际恢复保留了缓存进度，但恢复总数也含reroot、活跃数降到32以下解除门控，不能全归因于新的深层预测，也不是最终提交收益。</p><p>暂停全局880.26 token/s，低于LoopCache M1 925.68；等分暂停也未改善。尚未达到高batch SOTA，不进入正式64组。下一轮分离冗余读出门控的增量效果，并在所有臂统一预热后的逻辑空闲槽位顺序，另存协议与哈希。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与限制</a> · <a href="backup.json">直传备份回读</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(changes))
