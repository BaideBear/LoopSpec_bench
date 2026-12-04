"""Verify compact diagnostic traces and CSV aggregates without publishing timings as throughput."""
import csv,json,subprocess
from hashlib import sha256
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import ROOT,read_json,digest
HERE=Path(__file__).resolve().parent

def main():
 for name in ('compact-backup.json','terminal-backup.json'):
  proof=read_json(HERE/name);assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
 state=read_json(HERE/'status.json');assert state['stage']=='complete' and state['completed']==['loopcache1','shadowcache_zero','shadowcache_global2']
 analysis=read_json(HERE/'analysis.json');rows=[]
 for arm in state['completed']:
  directory=HERE/'traces'/arm;p=read_json(directory/'profile.json.gz');a=analysis['arms'][arm]
  assert p['role']=='diagnostic_trace_not_timing' and p['status']=='complete'
  assert p['code_commit'].startswith('bf71d30') and p['canonical_free_slots'] and len(p['profile']['captured'])==128
  for name,checksum in p['sources'].items():assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{p["code_commit"]}:{name}'])).hexdigest()==checksum
  assert all(r['tokens_per_second'] is None and r['speedup'] is None for r in p['arms'].values())
  assert p['arms'][arm]['status']=='ok' and p['arms'][arm]['first_differences']==[None]*64
  assert [r['output_sha256'] for r in p['arms'][arm]['timing']['requests']]==[digest(tokens) for tokens in p['arms']['ar']['sequences']]
  with (directory/'stats_nvtx_sum.csv').open() as f:nvtx={r['Range'].lstrip(':'):dict(total_ms=int(r['Total Time (ns)'])/1e6,instances=int(r['Instances'])) for r in csv.DictReader(f)}
  assert nvtx==a['nvtx_inclusive']
  with (directory/'stats_cuda_gpu_kern_sum.csv').open() as f:kernel_ns=sum(int(r['Total Time (ns)']) for r in csv.DictReader(f))
  assert kernel_ns/1e6==a['kernel_sum_ms']
  assert a['cells']==sum(r['cells'] for r in p['profile']['captured']) and a['topk_rows']==0
  rows.append(dict(arm=arm,captured_cores=128,actual_cells=a['cells'],kernel_sum_ms=a['kernel_sum_ms'],
   core_pass_inclusive_ms=nvtx['core_pass']['total_ms'],shadow_prepare_ms=nvtx.get('shadow_prepare',{}).get('total_ms',0),
   loopcache_step_inclusive_ms=nvtx.get('loopcache_step',{}).get('total_ms',0),
   shadow_step_inclusive_ms=nvtx.get('shadow_step',{}).get('total_ms',0)))
 for tag in ('initial','retry1'):
  failed=read_json(HERE/'preflight-failures'/tag/'status.json');assert failed['stage']=='failed' and not failed['completed']
 assert rows[0]['actual_cells']==rows[1]['actual_cells']
 with (HERE/'metrics.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 audit=dict(role='diagnostic_not_timing',verified_captured_windows=3,captured_cores_per_window=128,
  source_commit=p['code_commit'],formal_groups=0,speedup_claim=None,goal_complete=False,
  nested_nvtx_ranges_not_additive=True,failed_preflights_preserved=2,full_trace_backup=read_json(HERE/'terminal-backup.json'))
 (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained');labels=['LC M1','Zero cache','Global cache']
 for ax,key,title in zip(axes,('kernel_sum_ms','core_pass_inclusive_ms','shadow_prepare_ms'),('CUDA kernel sum (ms)','Instrumented core scope (inclusive ms)','Shadow prepare (ms)')):
  ax.bar(labels,[r[key] for r in rows],color=['#3d7bb0','#7296ad','#d57a32']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
 fig.suptitle('128-core diagnostic windows — NOT speed measurements; scopes can overlap')
 fig.savefig(HERE/'diagnostic.png',dpi=150);plt.close(fig)
 table=''.join(f'<tr><td>{r["arm"]}</td><td>{r["actual_cells"]}</td><td>{r["kernel_sum_ms"]:.3f}</td><td>{r["core_pass_inclusive_ms"]:.3f}</td><td>{r["shadow_prepare_ms"]:.3f}</td></tr>' for r in rows)
 (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>活跃链与缓存短窗口剖析</title><style>body{font:16px system-ui;max-width:1350px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}.note{background:#fff2dc;padding:15px}</style><h1>128-core短窗口：诊断，不作为速度成绩</h1><p>GPU7，源码bf71d30，B64/128-token开发输入，三个条件顺序各捕获一次第32至159次core。同卡同几何、统一逻辑空闲槽位，各目标输出匹配共享AR；原Huginn固定队列在GPU6继续。</p><p class="note">Profiler注入、同步和NVTX范围有明显成本。零缓存的shadow_step嵌套loopcache_step，shadow_plan也包含逐请求loopcache_plan，不能相加或直接把差值当生产开销。三个固定core窗口的提交进度与计算行也略有差异。此报告没有速度比，不能把kernel空隙解释成可直接消除的等待。</p><img src="diagnostic.png" alt="CPU与GPU分项诊断"><table><tr><th>条件</th><th>实际行</th><th>CUDA kernel总ms</th><th>core范围包含ms</th><th>缓存prepare ms</th></tr>'''+table+'''</table><p>LC与零缓存的kernel总时间均约2407ms，缓存版约2398ms；这不构成正常推理提速证据。全局缓存prepare约13.47ms，不能单凭这项解释端到端差距。结合正常测速中仅减少0.43%的计算行，下一步优先增加窄链的有效前瞻，继续保留当前负结果。</p><p>两次目录预检失败在测量前终止，日志保留。完整轨迹约20.4MB已从服务器直传共享存储回读；Git只收111.6KB精简原始包中的统计、输入与源码证据。<a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="analysis.json">完整分项</a> · <a href="compact-backup.json">精简包回读</a> · <a href="terminal-backup.json">原始轨迹回读</a> · <a href="../index.html">实验索引</a></p></html>''')
 print(json.dumps(audit))
if __name__=='__main__':main()
