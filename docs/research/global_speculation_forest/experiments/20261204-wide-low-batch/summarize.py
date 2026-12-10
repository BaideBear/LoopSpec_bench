"""Audit the completed B2/B4 static-capacity control without mixing rounds."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{n:03}.json.gz' for n in (5,6)]
packets=[read_json(p) for p in paths]
assert [p['batch'] for p in packets]==[2,4]
for key in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
 assert len({p[key] for p in packets})==1
assert packets[0]['tokens']==128 and packets[1]['input_ids'][:2]==packets[0]['input_ids']
rows=[];rankings={}
for p,path in zip(packets,paths):
 arms=p['arms'];best=max(('wavefront_quiet_metadata','copyloop_cycle_metadata','loopfill16_quiet_metadata'),key=lambda n:arms[n]['tokens_per_second'])
 rate=arms[best]['tokens_per_second']
 for row in audit(path):
  a=arms[row['arm']];row.update(relative_to_best_measured_control=a['tokens_per_second']/rate,
   same_execution_ar_speedup=a['tokens_per_second']/arms['ar_quiet_metadata']['tokens_per_second'])
  rows.append(row)
 rankings[p['batch']]={k:arms[k]['tokens_per_second'] for k in ('loopfill16_quiet_metadata','lowload_n16q4_quiet_metadata','load_joint16_quiet_metadata','load_joint16local_quiet_metadata')}
with (ROOT/'metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=len(rows),all_outputs_match_shared_ar=True,
 rankings=rankings,physical_arenas={str(p['batch']):p['resident_worker']['physical_arena'] for p in packets},
 scope='Two Diverse16 prefixes; one execution per arm; not formal mixed64; same arena within each batch only',
 sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'loopfill16_quiet_metadata':'LoopFill N16','lowload_n16q4_quiet_metadata':'Static N16 Q4',
 'load_joint16_quiet_metadata':'Online global floor16','load_joint16local_quiet_metadata':'Online local floor16'}
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for ax,field,title in zip(axes,('tokens_per_second','recurrent_forwards','rows_per_decode_token'),('Output tokens / second','Actual core forwards','Actual rows / decoded token')):
 for name,label in labels.items():
  v=[next(x[field] for x in rows if x['batch']==b and x['arm']==name) for b in (2,4)]
  ax.plot((2,4),v,'o-',label=label)
 ax.set_xticks((2,4));ax.set_xlabel('Batch size');ax.set_title(title);ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Huginn low-batch capacity control (one timing per arm)')
fig.savefig(ROOT/'wide-low-batch.png',dpi=140);plt.close(fig)
(ROOT/'README.md').write_text('''# B2/B4 每请求 N16 的容量控制

16 个开发测速臂全部匹配同卡共享 AR，原始收据通过代码摘要、token 和实际工作审计；无 OOM。
每臂一次，128 token。分别使用 Diverse16 前 2/4 条；同一 batch 内共用物理 arena，跨 batch 不同。

| B | LoopFill N16 | 静态 N16/Q4 | 在线全局总下限16 | 在线等分总下限16 |
|---|---:|---:|---:|---:|
| 2 | 31.113 | 29.476 | 28.826 | 29.179 |
| 4 | 59.272 | 56.263 | 53.802 | 53.209 |

单位 token/s。扩容和始终开启复制略有改善，仍落后同轮 LoopFill 约 5%–6%。
静态 Forest 最长 core 为 1032，LoopFill 为 796；单纯增加低负载预算尚不足以解释这段差距。
下一项固定 N16/Q4 与 shared-coda，用 R4/R8 对 R8/R16/R24、单分支对 Top-2 的两因素对照；
这是开发假设，不是已实现在线深度路由。当前没有据此改正式 64 次输入或原九个基线参数。

[图表](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [服务器直传与回读](backup.json)
''')
table=''.join(f'<tr><td>{r["batch"]}</td><td>{r["arm"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_best_measured_control"]:.3f}</td></tr>' for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>B2/B4 容量控制</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style><h1>B2/B4：扩宽复制树仍未追平 LoopFill</h1><p>16 个开发臂全部匹配共享 AR。静态 N16/Q4 较总预算下限16改善，但仍落后同轮 LoopFill 约5%–6%。每臂只计时一次；不同 batch 使用不同输入前缀和 arena，不能将曲线只解释为 batch 效应。</p><img src="wide-low-batch.png" alt="B2/B4吞吐、实际core和计算行对照"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对本轮最强对照</th></tr>'''+table+'''</table><p>这不是正式 mixed64 或全部九个对手的 SOTA 验收。</p><p><a href="README.md">结论</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">服务器备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(rankings))
