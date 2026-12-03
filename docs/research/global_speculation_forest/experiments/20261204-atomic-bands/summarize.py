"""Compare R24 with equally optimized LoopSpec baselines over all batch bands."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
status=read_json(ROOT/'status.json')
assert status['stage']=='complete' and [t['verified_arms'] for t in status['terminal']]==[7]*6
paths=list(reversed([ROOT/f'{i:03}.json.gz' for i in range(6)]))
paths.append(ROOT.parent/'20261204-atomic-cycle/001.json.gz')
packets=[read_json(p) for p in paths]
assert [r['batch'] for r in packets]==[1,2,4,8,16,32,64]
for field in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
    assert len({r[field] for r in packets})==1,field
labels={'wavefront_quiet_metadata':'WFD8',
    'loopspec_cycle_metadata':'LoopSpec single',
    'loopspec_dual_cycle_metadata':'LoopSpec dual',
    'feedback3r81624raw_shared_events_quiet_metadata':'Forest global R24',
    'feedback3r81624rawlocal_shared_events_quiet_metadata':'Forest local R24'}
rows=[];comparisons={}
for packet,path in zip(packets,paths,strict=True):
    assert packet['input_ids']==packets[-1]['input_ids'][:packet['batch']]
    assert packet['allocated_draft_depths']==[4,8,16,24]
    audited=audit(path)
    assert len(audited)==(11 if packet['batch']==64 else 7)
    best=max(packet['arms'][label]['tokens_per_second'] for label in list(labels)[:3])
    comparisons[str(packet['batch'])]={label:packet['arms'][label]['tokens_per_second']/best
                                     for label in list(labels)[3:]}
    for row in audited:
        if row['arm'] not in {*labels,'ar','ar_quiet_metadata'}:continue
        record=packet['arms'][row['arm']];t=record['timing']
        row.update(same_execution_ar_speedup=row['tokens_per_second']/packet['arms']['ar_quiet_metadata']['tokens_per_second'],
            relative_to_best_three_baselines=row['tokens_per_second']/best,
            core_metadata_stages=t['recurrent_forwards']-record['quiet_execution']['mapping_shifts'],
            decode_coda_rows=record['physical_readout']['coda_rows'],
            timing_source=str(path.relative_to(ROOT.parent)))
        rows.append(row)
with (ROOT/'metrics.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',new_timed_development_arms=42,
    imported_b64_arms=7,all_outputs_match_shared_ar=True,
    arena_scope='Same physical arena within each batch. B1-B16 reuse B32 arena; B64 has its larger arena.',
    comparisons= comparisons,sources={str(p.relative_to(ROOT.parent)):sha256_file(p) for p in paths}),indent=2)+'\n')
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for label,name in labels.items():
    series=[r for r in rows if r['arm']==label]
    for ax,field in zip(axes.flat,('tokens_per_second','same_execution_ar_speedup','relative_to_best_three_baselines','rows_per_decode_token')):
        ax.plot([r['batch'] for r in series],[r[field] for r in series],marker='o',label=name)
for ax,title in zip(axes.flat,('Output tokens / second','Speedup over metadata AR','Relative to best of WFD / LoopSpec single / dual','Executed rows / decode token')):
    ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32,64],[1,2,4,8,16,32,64])
    ax.set_xlabel('Batch size');ax.set_ylabel(title);ax.grid(alpha=.25);ax.legend(fontsize=8)
axes[1,0].axhline(1,color='black',ls='--',lw=1)
fig.suptitle('Huginn: R24 Forest against equally optimized LoopSpec baselines\nDiverse16 development inputs; 128 tokens/request; one timing per method and batch')
fig.savefig(ROOT/'atomic-batch-curves.png',dpi=140);plt.close(fig)
table=''.join('<tr><td>'+str(b)+'</td>'+''.join(f"<td>{next(r['tokens_per_second'] for r in rows if r['batch']==b and r['arm']==a):.3f}</td>" for a in labels)+'</tr>' for b in (1,2,4,8,16,32,64))
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn 全 batch 开发对照</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}table{border-collapse:collapse}th:first-child,td:first-child{text-align:left}</style>
<h1>Huginn：R24 Forest 与执行优化后的 LoopSpec</h1>
<p>新测 B1–B32 共 42 臂，复用同代码、同卡、同开发输入的 B64 七臂，全部匹配共享 AR。
每批每臂一次，固定 128 token/request。B1–B16 复用 B32 arena，B64 为单独较大 arena；同档位内物理资源相同。
B1–B8 取开发集前 B 条，B16 及以上重复完整 16 条，因此跨 B 曲线也包含输入构成变化；同档配对输入完全相同。</p>
<img src="atomic-batch-curves.png" alt="随Batch变化的吞吐、AR加速比、强对照差距和实际执行行数">
<table><tr><th>Batch</th>'''+''.join('<th>'+name+' token/s</th>' for name in labels)+'''</tr>'''+table+'''</table>
<p>速度包含 prefill。相对强对照只取本轮 WFD、LoopSpec 单草稿与双草稿中的最大值；
没有包含全部九个基线，也不是冻结 mixed64 验收。开发集较小，单次微小差距不代表稳定优势。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直接备份</a> · <a href="../index.html">全部报告</a></p></html>''')
for batch in (1,2,4,8,16,32,64):
    print(batch,{name:round(next(r['tokens_per_second'] for r in rows if r['batch']==batch and r['arm']==label),3) for label,name in labels.items()})
print(json.dumps(comparisons))
