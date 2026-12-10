"""Audit all finite cache-development receipts; keep short and full budgets separate."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from scripts.audit_forest_probe import audit
HERE=Path(__file__).resolve().parent

def main():
 proof=read_json(HERE/'terminal-backup.json');assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
 state=read_json(HERE/'status.json');assert state['stage']=='complete' and state['returncode']==0
 assert len(state['queue']['terminal'])==3
 rows=[];cache=[]
 for task in range(3):
  path=HERE/'receipts'/f'{task:03d}.json.gz';p=read_json(path);verified=audit(path)
  assert p['code_commit']=='60eb5842eb879e48954808124863bca962bd3d40'
  base=p['arms']['loopcache1']['timing'];zero=p['arms']['shadowcache_zero']['timing']
  for k in ('recurrent_forwards','loop_rows','loop_steps'):assert base[k]==zero[k]
  assert [r['output_sha256'] for r in base['requests']]==[r['output_sha256'] for r in zero['requests']]
  strongest='loopfill16' if p['batch']==1 else 'loopcache1';best=p['arms'][strongest]['tokens_per_second']
  for r in verified:
   a=p['arms'][r['arm']];s=a['timing'].get('shadow_cache',{})
   rows.append(dict(task=task,batch=p['batch'],tokens_per_request=p['tokens'],method=r['arm'],
    tokens_per_second=r['tokens_per_second'],speedup_vs_ar=r['speedup'],relative_to_control=r['tokens_per_second']/best,
    strongest_control=strongest,core_forwards=r['recurrent_forwards'],actual_rows=a['timing']['loop_rows'],
    restorations=s.get('restorations'),restored_loops=s.get('restored_loops'),borrowing_passes=s.get('borrowing_passes'),
    peak_request_cached=s.get('peak_request_cached'),evicted=s.get('evicted'),exact=True))
   if s:cache.append(dict(task=task,batch=p['batch'],method=r['arm'],state=s))
 assert len(rows)==16
 with (HERE/'metrics.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 result=dict(role='development_only_not_mixed64',timed_arms=16,all_exact=True,goal_complete=False,
  cache_counters=cache,source_commit=p['code_commit'],formal_groups=0,
  findings=['Zero control has identical core/row/step/output work to LC M1.',
   'B64 global and local restore 100 branches / 116 loops; no budget borrowing.',
   'B64 global remains below LC and zero control; local small lead over LC is below zero control.',
   'B1 remains substantially below LoopFill N16. No formal expansion justified.'])
 (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
 fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
 for task,ax in enumerate(axes):
  data=[r for r in rows if r['task']==task]
  ax.barh([r['method'] for r in data],[r['tokens_per_second'] for r in data],color=['#d67833' if r['method'].startswith('shadowcache') else '#3f7db0' for r in data])
  ax.set_title(f"B{data[0]['batch']} / {data[0]['tokens_per_request']} tokens"+(' (short validation)' if task==0 else ''))
  ax.set_xlabel('Output tokens / second');ax.grid(axis='x',alpha=.2)
 fig.suptitle('Ouro-1.4B d1 — real branch cache; development only, one pass per arm')
 fig.savefig(HERE/'performance.png',dpi=150);plt.close(fig)
 table=''.join(f'<tr><td>{r["batch"]}/{r["tokens_per_request"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.2f}</td><td>{r["relative_to_control"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["restorations"]}</td><td>{r["restored_loops"]}</td></tr>' for r in rows)
 (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>轻量活跃链与分支缓存</title><style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}th,td{padding:9px;border-bottom:1px solid #ddd}.note{background:#fff1db;padding:16px}</style><h1>真实恢复成立，但还没有净吞吐优势</h1><p>GPU7，源码60eb584；三个开发任务16个计时臂全部匹配共享SGLang AR，无OOM。每臂一次，无新校准。同物理arena、预热后统一逻辑空闲槽位；B1复用较大arena，各方法一致。GPU6同时运行原Huginn固定队列。</p><p class="note">B32只有16-token短验证，不与128-token点连成性能曲线。B64全局缓存912.5 token/s，LC922.9、零缓存954.2、等分缓存933.6。全局/等分同样恢复100个分支、116个loop，但没有跨请求借用，不能将结果归因于全局分配。B1仍明显低于LoopFill。单次测量的微小差异不证明稳定优势，本候选不扩大正式测试。</p><img src="performance.png" alt="分预算展示吞吐"><table><tr><th>B/tokens</th><th>方法</th><th>token/s</th><th>相对强对照</th><th>core</th><th>实际行</th><th>恢复</th><th>保留loop</th></tr>'''+table+'''</table><p>恢复loop只代表继续使用已有状态，不是最终输出接受收益。原LC baseline与模型kernel未修改。<a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="terminal-backup.json">共享存储回读</a> · <a href="README.md">结论与限制</a> · <a href="../index.html">全部实验</a></p></html>''')
 print(json.dumps(dict(timed_arms=len(rows),formal_groups=0,all_exact=True)))

if __name__=='__main__':main()
