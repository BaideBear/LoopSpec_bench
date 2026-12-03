"""Audit readout-depth x branching controls, never combine fastest endpoints."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{i:03}.json.gz' for i in range(4)]
assert len(audit(paths[0]))==8
packets=[read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets]==[4,2,1]
assert all(p['tokens']==128 for p in packets)
for key in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
 assert len({p[key] for p in packets})==1
assert all(p['input_ids']==packets[0]['input_ids'][:p['batch']] for p in packets)
assert all(p['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena'] for p in packets)
rows=[];ranking={}
for p,path in zip(packets,paths[1:]):
 arms=p['arms'];best=max(('copyloop_cycle_metadata','loopfill16_quiet_metadata'),key=lambda n:arms[n]['tokens_per_second']);rate=arms[best]['tokens_per_second']
 ranking[p['batch']]=dict(best_measured_control=best,tokens_per_second=rate)
 for row in audit(path):
  row['relative_to_best_measured_control']=row['tokens_per_second']/rate
  row['same_execution_ar_speedup']=row['tokens_per_second']/arms['ar_quiet_metadata']['tokens_per_second']
  row['decode_coda_rows']=arms[row['arm']]['physical_readout']['coda_rows']
  rows.append(row)
with (ROOT/'metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=24,short_validation_arms=8,
 all_outputs_match_shared_ar=True,same_physical_arena=True,ranking=ranking,sources={p.name:sha256_file(p) for p in paths},
 scope='Static two-factor development controls; not online depth routing or formal mixed64'),indent=2)+'\n')
labels={'copyloop_cycle_metadata':'CopyLoop','loopfill16_quiet_metadata':'LoopFill N16',
 'lowload_n16q4_quiet_metadata':'R8/16/24 single','lowdepth_lateall_quiet_metadata':'R8/16/24 Top-2',
 'lowdepth_earlysingle_quiet_metadata':'R4/8 single','lowdepth_earlyall_quiet_metadata':'R4/8 Top-2'}
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for ax,field,title in zip(axes.flat,('tokens_per_second','relative_to_best_measured_control','recurrent_forwards','rows_per_decode_token'),
 ('Output tokens / second','Relative to strongest of two controls','Actual core forwards','Actual rows / decoded token')):
 for name,label in labels.items():
  ax.plot((1,2,4),[next(r[field] for r in rows if r['batch']==b and r['arm']==name) for b in (1,2,4)],'o-',label=label)
 ax.set_xscale('log',base=2);ax.set_xticks((1,2,4),('1','2','4'));ax.set_xlabel('Batch size');ax.set_title(title);ax.grid(alpha=.2)
 if field=='relative_to_best_measured_control':ax.axhline(1,color='black',ls='--',lw=1)
axes[0,0].legend(fontsize=8);fig.suptitle('Huginn N16 / Q4: readout depth and branching (one timing per arm)')
fig.savefig(ROOT/'lowdepth-factor.png',dpi=140);plt.close(fig)
(ROOT/'README.md').write_text('''# 低 batch：草稿深度 × 分支数

24个128-token测速臂与8个短验证臂全部匹配共享AR。保持N16/Q4、全局候选分配、共享coda，
只交叉改变读出R4/R8与R8/R16/R24，以及单分支与Top-2。所有正式长度开发臂同卡同物理arena。

| B | CopyLoop | LoopFill N16 | 深单分支 | 深Top-2 | 浅单分支 | 浅Top-2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 |29.278|22.047|27.235|26.839|25.002|22.381|
| 2 |23.607|31.399|29.110|31.588|26.878|31.126|
| 4 |43.826|57.523|53.689|58.532|53.841|59.331|

单位token/s。B2/B4的深Top-2实际core由1032降至936，约减少9.3%；
B1则保持536且计算行增加，吞吐下降。浅Top-2在B4最好，但B1明显落后CopyLoop，
不能将不同档最快静态结果拼成一个在线算法。一次测量的0.6%–3.1%差距不足以宣称稳健领先。

下一项在线规则保持R8/R16/R24，A>4时N3单分支且关闭复制，A=2–4时每请求N16、Top-2、Q4，
A=1时N16单分支、Q4。必须用全局与同总预算等分版本重测实际尾部切换。
这只是后续假设，本目录不包含该在线规则的速度，也不是正式mixed64验收。

[图表](report.html) · [CSV](metrics.csv) · [审计](audit.json) · [服务器备份](backup.json)
''')
table=''.join(f'<tr><td>{r["batch"]}</td><td>{r["arm"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["relative_to_best_measured_control"]:.3f}</td></tr>' for r in sorted(rows,key=lambda r:r['batch']))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>低batch深度与分支</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style><h1>低 batch：提前读出与增加分支的作用不同</h1><p>24个测速臂全部匹配共享AR。B2/B4增加分支减少串行core；B1更多分支增加无效计算，提前读出也未胜过CopyLoop。所有臂同卡同arena，每臂一次。</p><img src="lowdepth-factor.png" alt="B1/B2/B4的吞吐、强对照比例、core及计算行"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对本轮最强对照</th></tr>'''+table+'''</table><p>不同batch采用Diverse16的不同输入前缀，曲线并非单独的batch因果效应。0.6%–3.1%的单次优势不代表稳定SOTA；未覆盖全部九个对手或正式mixed64，在线策略未在本目录测速。</p><p><a href="README.md">结论与下一步</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(ranking))
