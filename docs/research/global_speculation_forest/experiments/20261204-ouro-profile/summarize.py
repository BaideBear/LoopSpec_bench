"""Compact presentation of two sequential diagnostic traces; never speedup."""
import hashlib,json,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import ROOT as REPO,read_json
ROOT=Path(__file__).resolve().parent
report=read_json(ROOT/'analysis.json')
for arm,summary in report['arms'].items():
 p=ROOT/arm/'profile.json.gz';r=read_json(p)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==summary['receipt_sha256']
 assert r['kind']=='forest-development-profile-v1' and r['status']=='complete'
 assert r['profile']['requested_steps']==128 and len(r['profile']['captured'])==128
 ref=r['arms']['ar']['sequences']
 for record in r['arms'].values():
  assert record['status']=='ok' and record['speedup'] is None and record['tokens_per_second'] is None
  assert record['first_differences']==[None]*64
 for name,expected in r['sources'].items():
  source=subprocess.check_output(['git','-C',str(REPO),'show',f'{r["code_commit"]}:{name}'])
  assert hashlib.sha256(source).hexdigest()==expected
names=list(report['arms']);labels=['LoopCache M1','Forest online']
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,values,title in zip(axes,([report['arms'][n]['captured_rows'] for n in names],
 [report['arms'][n]['gpu_kernel_ms_by_launch_scope']['readout_select'] for n in names],
 [report['arms'][n]['kernel_union_ms'] for n in names]),('Executed rows in capture','Readout selection GPU kernels (ms)','All GPU kernels union (ms)')):
 ax.bar(labels,values,color=['#4c78a8','#f58518']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('Ouro-1.4B B64 diagnostic: 128 core forwards each, unequal output work')
fig.savefig(ROOT/'ouro-profile.png',dpi=140);plt.close(fig)
(ROOT/'README.md').write_text('''# Ouro-1.4B B64：LoopCache M1 与 Forest 的短轨迹

两个方法在GPU6顺序采集各128次core（32–159）；常驻GPU7不执行推理。代码21bfc91，
Diverse16重复四份，输出128token/请求。原始输出均匹配同卡共享AR，所有profile吞吐/加速字段为空。

| 捕获量 | LoopCache M1 | Forest load_joint16 |
|---|---:|---:|
| 实际core行 |26400|29064|
| GPU kernel并集ms |2399.7|2518.8|
| 读出选择GPU kernel ms |8.44|71.07|
| 读出选择NVTX包含ms |152.6|390.0|

读出选择是可优化的候选成本；Forest也执行更多候选行。不能据此断言全部差距由top-k造成，
也不能将这些诊断耗时当作正式速度或直接相减预测收益。两方法捕获forward数相同，但输出进度、
上下文和计算行不同。NVTX包含时间相互嵌套，并含注入/同步开销；GPU归属以CUDA API correlation ID对应的最内层命名scope判定。
`core_pass`残余包含未单列的词表投影等工作；readout_select专指已产出logits之后的选择/置信度路径。

当前候选仍使用完整词表归一化Top-2；下一项可验证假设是融合归一化和Top-2，
保留完整词表分母、target argmax与ties语义，并把同一执行优化开放给所有需要该操作的基线。
尚未实现或测速该kernel，不声称已得到收益。

[分析JSON](analysis.json) · [图表](report.html) · [原始trace直传备份](backup.json)
本目录只存紧凑收据、CSV、分析与图表；两份原始nsys-rep在约5.37MiB服务器归档中，已整包回读核对SHA-256。
不重复把派生SQLite或原始大轨迹加入Git。重建分析可使用早期Huginn报告的analyze.py函数。
''')
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ouro大batch诊断</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px}img{max-width:100%}</style><h1>Ouro B64：置信度读出与候选计算成本</h1><p>两个方法顺序采集各128次core，实际输出工作不同；这不是速度或加速比测量。Forest有更多计算行，读出选择GPU kernel约71.1ms，对照约8.4ms。仍需一次独立优化的同卡测速检验是否改善。</p><img src="ouro-profile.png" alt="两份轨迹中的计算行、读出选择GPU时间及全部GPU时间"><p>NVTX时间包含嵌套和profiler开销，不可相加。实际核心计算和输入进度不同，不能用此图直接作算法速度排序。</p><p><a href="README.md">证据与限制</a> · <a href="analysis.json">分析JSON</a> · <a href="backup.json">原始trace备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print('Verified source pins and diagnostic-only records for both traces')
