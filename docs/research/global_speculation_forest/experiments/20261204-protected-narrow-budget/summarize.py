"""Reopen all confidence-budget receipts and distinguish real allocation from speed gain."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json, digest
from scripts.audit_forest_probe import audit
HERE=Path(__file__).resolve().parent

def main():
 proof=read_json(HERE/'terminal-backup.json');assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
 terminal=read_json(HERE/'status.json');assert terminal['stage']=='complete' and terminal['returncode']==0
 assert len(terminal['queue']['terminal'])==3
 rows=[];counters=[]
 for task in range(3):
  path=HERE/'receipts'/f'{task:03d}.json.gz';p=read_json(path);verified=audit(path)
  assert p['code_commit']=='0ff2ddf8452f91aac6200f21f0670d2b1a332ad0'
  base=p['arms']['loopcache1']['timing'];off=p['arms']['chain_suffix0']['timing']
  for field in ('recurrent_forwards','loop_rows','loop_steps'):assert base[field]==off[field]
  assert [r['output_sha256'] for r in base['requests']]==[r['output_sha256'] for r in off['requests']]
  strongest='loopfill16' if p['batch']==1 else 'loopcache1';best=p['arms'][strongest]['tokens_per_second']
  for r in verified:
   a=p['arms'][r['arm']];t=a['timing'];b=t.get('narrow_budget',{});s=t.get('narrow_chain',{})
   rows.append(dict(task=task,batch=p['batch'],tokens_per_request=p['tokens'],method=r['arm'],
    tokens_per_second=r['tokens_per_second'],speedup_vs_ar=r['speedup'],relative_to_control=r['tokens_per_second']/best,
    strongest_control=strongest,core_forwards=r['recurrent_forwards'],actual_rows=t['loop_rows'],
    gamma=t['gamma'],rows_per_decoded_token=t['loop_rows_per_decoded_token'],
    paused_node_steps=b.get('paused_node_steps'),resumed_nodes=b.get('resumed_nodes'),resume_progress=b.get('resume_progress'),
    borrowing_passes=b.get('borrowing_passes'),protection=b.get('protection'),
    protected_cells=b.get('protected_cells'),expansion_passes=b.get('expansion_passes'),expansion_cells=b.get('expansion_cells'),
    invested_paused=b.get('invested_paused'),unit_rank_paused=b.get('unit_rank_paused'),feedback_agreements=b.get('feedback_agreements'),
    feedback_disagreements=b.get('feedback_disagreements'),cascade_extra_commits=s.get('cascade_extra_commits'),exact=True))
   if b:counters.append(dict(task=task,batch=p['batch'],method=r['arm'],state={k:v for k,v in b.items() if k!='trace'},trace_events=len(b['trace']),trace_sha256=digest(b['trace'])))
  if p['batch']==1:
   local=p['arms']['chain_budget_local3']['timing'];glob=p['arms']['chain_budget_global3']['timing']
   for field in ('recurrent_forwards','loop_rows','loop_steps'):assert local[field]==glob[field]
 assert len(rows)==27
 with (HERE/'metrics.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 result=dict(role='development_only_not_mixed64',source_commit=p['code_commit'],timed_arms=27,formal_groups=0,
  all_exact=True,goal_complete=False,budget_counters=counters,
  findings=['Protected B64 lowers core277->261 and eliminates invested/unit-rank pauses.',
   'Protected global883.913 and local884.784 remain below LC914.802 and raw909.829.',
   'Protected global needs 8392 expanded-envelope cells and borrows in only3 passes.',
   'This remains development-only; no full64 or overall SOTA claim.'])
 (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
 fig,axes=plt.subplots(1,3,figsize=(18,6),layout='constrained')
 for task,ax in enumerate(axes):
  data=[r for r in rows if r['task']==task]
  ax.barh([r['method'] for r in data],[r['tokens_per_second'] for r in data],color=['#c96c36' if r['method'].startswith('chain_budget') else '#397daf' for r in data])
  ax.set_title(f"B{data[0]['batch']} / {data[0]['tokens_per_request']} tokens"+(' (short validation)' if task==0 else ''))
  ax.set_xlabel('Output tokens / second');ax.grid(axis='x',alpha=.2)
 fig.suptitle('Protected-prefix narrow-chain execution — development only; one pass per arm')
 fig.savefig(HERE/'performance.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 data=[r for r in rows if r['batch']==64 and r['method'] in ('loopcache1','chain_suffix4','chain_budget_global3','chain_budget_protected_local3','chain_budget_protected_global3')]
 for ax,key,title in zip(axes,('core_forwards','actual_rows'),('Actual core forwards','Actual computed rows')):
  ax.barh([r['method'] for r in data],[r[key] for r in data]);ax.set_title(title);ax.grid(axis='x',alpha=.2)
 fig.suptitle('B64 — protected progress restores serial depth; extra row cost remains')
 fig.savefig(HERE/'work.png',dpi=150);plt.close(fig)
 table=''.join(f'<tr><td>{r["batch"]}/{r["tokens_per_request"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_control"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["borrowing_passes"]}</td></tr>' for r in rows)
 (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>窄链保护路径与可选预算</title><style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}th,td{padding:9px;border-bottom:1px solid #ddd}.note{background:#fff1db;padding:16px}</style><h1>关键路径等待减少，仍未超过强对照</h1><p>源码0ff2ddf，GPU7；三个开发任务27个计时臂全部逐token匹配共享SGLang AR，无OOM。每臂一次，统一预热后空闲逻辑槽位，同任务同arena。GPU6原Huginn冻结队列继续。没有新校准或正式条目重抽样。</p><p class="note">B64保护全局883.913 token/s，保护等分884.784，严格全局823.930；同轮LC914.802、原窄链909.829。保护使core277→261，实际行35806→37436。硬预算暂停10171个单位排名node-step及127个已投入node-step；保护后两者为0。保护预算189个pass扩张8392个cell，真实借用仅3个pass。不能把恢复串行深度当作已经超过强对照。B32/16-token仅短验证。</p><img src="performance.png" alt="不同预算模式吞吐"><img src="work.png" alt="core与实际计算行"><table><tr><th>B/tokens</th><th>方法</th><th>token/s</th><th>相对强对照</th><th>core</th><th>实际行</th><th>借用pass</th></tr>'''+table+'''</table><p>边权只是suffix频率和跨深度winner差值的未校准排名，不是接受概率。每请求精确根和保护前缀必进；有效上限是max(3×活跃数,保护总量)，实际扩张明确记录。所有提交来自完整target。审计核对实际executor行、必进根、暂停恢复、预算上限和父KV就绪witness。当前不扩大此候选的正式测试。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与计数</a> · <a href="terminal-backup.json">共享存储回读</a> · <a href="README.md">结论与限制</a> · <a href="../index.html">全部实验</a></p></html>''')
 print(json.dumps(dict(timed_arms=27,all_exact=True,formal_groups=0)))

if __name__=='__main__':main()
