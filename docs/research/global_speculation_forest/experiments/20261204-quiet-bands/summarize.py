"""Audit the two new bands and plot compatible development receipts by batch."""
import csv
from copy import deepcopy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
old=ROOT.parent/'20261204-quiet-execution/001.json.gz'
paths=[ROOT/'001.json.gz',ROOT/'000.json.gz',old]
receipts=[read_json(p) for p in paths]
assert [r['batch'] for r in receipts]==[16,32,64]
assert read_json(ROOT/'status.json')['stage']=='complete'
for field in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
    assert len({r[field] for r in receipts})==1,(field,'incompatible plot sources')
for r in receipts[:2]:
    assert r['input_ids']==receipts[2]['input_ids'][:r['batch']]
    a,b=[r['arms'][arm]['timing']['forest']['config'] for arm in (
        'feedback3r816raw_shared_events_quiet_metadata','feedback3r816rawlocal_shared_events_quiet_metadata')]
    assert {k for k in a if a[k]!=b[k]}=={'allocation'}
    assert a['allocation']=='global' and b['allocation']=='independent'
rows=[];selected=('ar','ar_quiet_metadata','wavefront','wavefront_quiet_metadata',
                  'feedback3r816raw_shared_events_quiet_metadata','feedback3r816rawlocal_shared_events_quiet_metadata')
for r,path in zip(receipts,paths,strict=True):
    all_rows=audit(path)
    assert len(all_rows)==(12 if r['batch']==64 else 6)
    for row in all_rows:
        if row['arm'] not in selected:continue
        row['same_execution_ar_speedup']=row['tokens_per_second']/r['arms']['ar_quiet_metadata']['tokens_per_second']
        arm=r['arms'][row['arm']];b=arm['quiet_execution']
        row.update(metadata_stages=arm['timing']['recurrent_forwards']-b['core_forwards']+b['metadata_stages'],
                   timing_source=str(path.relative_to(ROOT.parent)))
        rows.append(row)
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',new_timed_development_arms=12,
    imported_b64_arms=5,all_outputs_match_shared_ar=True,global_local_differ_only_in_allocation=True,
    plot_scope='Same GPU, code, prompt set and output budget; separate once-per-arm development executions',
    sources={str(p.relative_to(ROOT.parent)):sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'wavefront':'WFD8 original','wavefront_quiet_metadata':'WFD8 metadata',
        'feedback3r816raw_shared_events_quiet_metadata':'Global N3 metadata',
        'feedback3r816rawlocal_shared_events_quiet_metadata':'Local N3 metadata'}
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for arm,label in labels.items():
    values=[r for r in rows if r['arm']==arm]
    for ax,field in zip(axes,('tokens_per_second','same_execution_ar_speedup')):
        ax.plot([r['batch'] for r in values],[r[field] for r in values],marker='o',
                linestyle='--' if arm=='wavefront' else '-',label=label)
for ax in axes:
    ax.set_xscale('log',base=2);ax.set_xticks([16,32,64],[16,32,64]);ax.set_xlabel('Batch size')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
axes[0].set_ylabel('Output tokens / second');axes[1].set_ylabel('Speedup over same-card metadata AR')
fig.suptitle('Huginn: execution reuse with global/local confidence allocation\nDiverse16 development prompts; 128 tokens/request; once per arm; not mixed64')
fig.savefig(ROOT/'batch-curves.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['batch']}</td><td>{r['arm']}</td><td>{r['tokens_per_second']:.2f}</td><td>{r['same_execution_ar_speedup']:.3f}</td><td>{r['recurrent_forwards']}</td><td>{r['rows_per_decode_token']:.3f}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn高batch：全局与逐请求分配</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn：高 batch 的全局与逐请求分配</h1><p>新增 B32/B16 各六臂，均匹配共享 AR。
B64 点来自上一份已完成收据；代码、GPU、开发输入集合、输出预算相同，每臂一次。
逐请求 N3 的 B64 尚未测量，因此曲线在 B32 结束，未补零或推算。</p>
<img src="batch-curves.png" alt="不同batch的吞吐和相对共同优化AR的速度">
<table><tr><th>Batch</th><th>方法</th><th>token/s</th><th>× metadata AR</th><th>实际 core 次数</th><th>每token计算行</th></tr>'''+table+'''</table>
<p>两个新档位的全局与逐请求 N3 只相差 allocation，均用 R8/16 与相同 metadata 路径。
这是开发验证，不是正式 mixed64 或全部基线 SOTA 验收。</p><p><a href="README.md">结论与限制</a> ·
<a href="metrics.csv">CSV</a> · <a href="../index.html">全部报告入口</a></p></html>''')
print('Verified 12 new arms and 5 imported B64 arms')
for r in rows:print(r['batch'],r['arm'],round(r['tokens_per_second'],3),r['recurrent_forwards'])
