"""Audit new R24 B32/B16 pairs and import compatible B64 development receipts."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
assert read_json(ROOT/'status.json')['stage']=='complete'
assert [t['verified_arms'] for t in read_json(ROOT/'status.json')['terminal']]==[7,7]
paths=[ROOT/'001.json.gz',ROOT/'000.json.gz',ROOT.parent/'20261204-r24-feedback/001.json.gz']
packets=[read_json(p) for p in paths]
assert [r['batch'] for r in packets]==[16,32,64]
for k in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
    assert len({r[k] for r in packets})==1,k
labels={'wavefront_quiet_metadata':'WFD8'}
for suffix,name in (('','Global'),('local','Local')):
    labels[f'feedback3r816raw{suffix}_shared_events_quiet_metadata']=name+' R8/16'
    labels[f'feedback3r81624raw{suffix}_shared_events_quiet_metadata']=name+' R8/16/24'
rows=[];comparisons={}
for r,p in zip(packets,paths,strict=True):
    assert r['input_ids']==packets[2]['input_ids'][:r['batch']]
    assert r['allocated_draft_depths']==[4,8,16,24]
    audited=audit(p);assert len(audited)==7
    for suffix,name in (('','Global'),('local','Local')):
        a,b=[r['arms'][f'feedback3{depth}raw{suffix}_shared_events_quiet_metadata'] for depth in ('r816','r81624')]
        fa,fb=[v['timing']['forest'] for v in (a,b)]
        assert {k for k in fa['config'] if fa['config'][k]!=fb['config'][k]}=={'readout_depths'}
        assert fa['candidate_options']==fb['candidate_options']
        comparisons[f"B{r['batch']}-{name}"]=dict(rate_change=b['tokens_per_second']/a['tokens_per_second']-1,
            core_change=b['timing']['recurrent_forwards']-a['timing']['recurrent_forwards'],
            coda_row_change=b['physical_readout']['coda_rows']/a['physical_readout']['coda_rows']-1)
    for row in audited:
        arm=r['arms'][row['arm']];t=arm['timing']
        row.update(same_execution_ar_speedup=row['tokens_per_second']/r['arms']['ar_quiet_metadata']['tokens_per_second'],
            max_request_steps=max(q['loop_steps'] for q in t['requests']),mean_request_steps=t['loop_steps']/r['batch'],
            decode_coda_rows=arm['physical_readout']['coda_rows'],
            coda_rows_per_decode_token=arm['physical_readout']['coda_rows']/t['decoded_tokens'],
            timing_source=str(p.relative_to(ROOT.parent)))
        rows.append(row)
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',new_timed_development_arms=14,imported_b64_arms=7,
    all_outputs_match_shared_ar=True,only_readout_depths_changed_within_pairs=True,
    arena_scope='Shared physical arena within each batch; B16 reuses B32 arena; B64 from separate larger arena',
    comparisons=comparisons,sources={str(p.relative_to(ROOT.parent)):sha256_file(p) for p in paths}),indent=2)+'\n')
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for arm,name in labels.items():
    v=[r for r in rows if r['arm']==arm]
    for ax,field in zip(axes.flat,('tokens_per_second','same_execution_ar_speedup','recurrent_forwards','coda_rows_per_decode_token')):
        ax.plot([r['batch'] for r in v],[r[field] for r in v],marker='s' if '24' in arm else 'o',
                linestyle='-' if '24' in arm or arm.startswith('wavefront') else '--',label=name)
for ax,label in zip(axes.flat,('Output tokens / second','Speedup over metadata AR','Actual recurrent core calls','Decode coda rows / decode token')):
    ax.set_xscale('log',base=2);ax.set_xticks([16,32,64],[16,32,64]);ax.set_xlabel('Batch size');ax.set_ylabel(label)
    ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Huginn: R24 feedback across batch sizes, with matched controls\nDiverse16 development prompts; 128 tokens/request; once per arm; B64 imported, not repeated')
fig.savefig(ROOT/'batch-curves.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['batch']}</td><td>{r['arm']}</td><td>{r['tokens_per_second']:.3f}</td><td>{r['same_execution_ar_speedup']:.3f}</td><td>{r['recurrent_forwards']}</td><td>{r['rows_per_decode_token']:.3f}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Huginn R24 跨 Batch 对照</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn：R24 反馈随 Batch Size 的变化</h1><p>新增 B32/B16 各七臂，全部匹配同卡共享 AR。
B64 来自前轮相同代码、GPU、输入集合和输出预算的已保存收据，没有重复计时。
每个 batch 内所有臂共享物理 arena；B16 复用 B32 arena，B64 的 arena 更大。</p>
<img src="batch-curves.png" alt="不同batch下R24的吞吐、AR加速比、实际core和coda计算行">
<table><tr><th>Batch</th><th>方法</th><th>token/s</th><th>× metadata AR</th><th>实际 core 次数</th><th>每token计算行</th></tr>'''+table+'''</table>
<p>这是开发输入的单次对照，尚未完成正式 mixed64 及所有强基线验收。解码 coda 行计数不含 prefill，
总耗时包含 prefill。各配对只改变读出深度，不能把额外读出当作免费信号。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="../index.html">全部报告</a></p></html>''')
for r in rows:print(r['batch'],r['arm'],round(r['tokens_per_second'],3),r['recurrent_forwards'])
print(json.dumps(comparisons,indent=2))
