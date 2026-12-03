"""Audit CopyLoop phase reuse and its matched B64/B1 Forest controls."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
paths=[ROOT/f'{i:03}.json.gz' for i in range(3)]
status=read_json(ROOT/'status.json')
assert status['stage']=='complete' and [r['verified_arms'] for r in status['terminal']]==[10]*3
assert len(audit(paths[0]))==10
packets=[read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets]==[64,1] and all(p['tokens']==128 for p in packets)
for field in ('model','code_commit','gpu_uuid','inputs_sha256','tokens'):
    assert len({p[field] for p in packets})==1
assert packets[1]['input_ids']==packets[0]['input_ids'][:1]
rows=[];comparisons={};rankings={}
for r,path in zip(packets,paths[1:],strict=True):
    audited=audit(path);assert len(audited)==10
    old=r['arms']['copyloop'];t0=old['timing']
    for mode in ('serial','metadata'):
        arm=r['arms']['copyloop_cycle_'+mode];t=arm['timing']
        for field in ('output_tokens','decoded_tokens','loop_steps','loop_rows','recurrent_forwards',
                      'max_forward_requests','max_width','mixed_forwards'):
            assert t0[field]==t[field],(r['batch'],mode,field)
        assert old['physical_readout']==arm['physical_readout']
        for a,b in zip(t0['requests'],t['requests'],strict=True):
            for field in ('request_id','input_sha256','output_sha256','output_tokens','loop_steps','loop_rows'):
                assert a[field]==b[field],(mode,field)
        comparisons[f"B{r['batch']}-{mode}"]=dict(rate_change=arm['tokens_per_second']/old['tokens_per_second']-1,
            work_identical=True,atomic_cycles=t['atomic_cycles'],physical_bulk=arm['quiet_execution'])
    controls=('wavefront_quiet_metadata','loopspec_cycle_metadata','loopspec_dual_cycle_metadata','copyloop_cycle_metadata')
    best=max(controls,key=lambda name:r['arms'][name]['tokens_per_second']);rate=r['arms'][best]['tokens_per_second']
    rankings[str(r['batch'])]=dict(best_control=best,rate=rate,
        global_r24_ratio=r['arms']['feedback3r81624raw_shared_events_quiet_metadata']['tokens_per_second']/rate,
        local_r24_ratio=r['arms']['feedback3r81624rawlocal_shared_events_quiet_metadata']['tokens_per_second']/rate)
    for row in audited:
        record=r['arms'][row['arm']];t=record['timing'];q=record['quiet_execution']
        row.update(same_execution_ar_speedup=row['tokens_per_second']/r['arms']['ar_quiet_metadata']['tokens_per_second'],
            relative_to_best_four_controls=row['tokens_per_second']/rate,
            decode_coda_rows=record['physical_readout']['coda_rows'],
            core_metadata_stages=t['recurrent_forwards']-q['mapping_shifts'],
            atomic_scheduler_steps=t.get('atomic_cycles',{}).get('scheduler_steps'),
            atomic_phases=t.get('atomic_cycles',{}).get('phases'),
            atomic_bulk_forwards=t.get('atomic_cycles',{}).get('bulk_forwards'))
        rows.append(row)
with (ROOT/'metrics.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=10,timed_development_arms=20,
    all_outputs_match_shared_ar=True,copyloop_core_coda_and_request_work_identical_within_pairs=True,
    scope='B64/B1 development only; not frozen mixed64 or all-baseline SOTA',
    arena_scope='Shared 80-row/request arena among all arms within each band; B1 reuses B64 physical arena',
    comparisons=comparisons,rankings=rankings,sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'wavefront_quiet_metadata':'WFD8','loopspec_cycle_metadata':'LoopSpec single',
    'loopspec_dual_cycle_metadata':'LoopSpec dual','copyloop':'CopyLoop original',
    'copyloop_cycle_serial':'CopyLoop serial','copyloop_cycle_metadata':'CopyLoop metadata',
    'feedback3r81624raw_shared_events_quiet_metadata':'Forest global R24',
    'feedback3r81624rawlocal_shared_events_quiet_metadata':'Forest local R24'}
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
for column,batch in enumerate((64,1)):
    selected=[next(x for x in rows if x['batch']==batch and x['arm']==arm) for arm in labels]
    for ax,field,title in zip(axes[:,column],('tokens_per_second','core_metadata_stages'),
                              ('Output tokens / second','Actual core metadata stages')):
        bars=ax.barh(list(labels.values()),[x[field] for x in selected]);ax.invert_yaxis()
        ax.set_title(f'B{batch}: '+title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.bar_label(bars,fmt='%.2f' if field=='tokens_per_second' else '%.0f',padding=3,fontsize=8)
        ax.set_xlim(0,max(x[field] for x in selected)*1.2)
fig.suptitle('Huginn: CopyLoop execution reuse and R24 Forest\n128 tokens/request; same physical arena within each band; one timing per arm')
fig.savefig(ROOT/'copyloop-controls.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{x['batch']}</td><td>{x['arm']}</td><td>{x['tokens_per_second']:.3f}</td><td>{x['relative_to_best_four_controls']:.3f}</td><td>{x['recurrent_forwards']}</td><td>{x['core_metadata_stages']}</td><td>{x['rows_per_decode_token']:.3f}</td></tr>" for x in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CopyLoop 执行复用与 R24 对照</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>CopyLoop 因果阶段执行复用：B64 / B1</h1>
<p>10 个短验证臂和 20 个开发测速臂匹配共享 AR。CopyLoop 原路径、serial、metadata 保持实际 core、解码 coda/head、每请求计算及输出一致。
CPU 物理检查另外覆盖强制拆分前沿，阶段顺序不变，所有阶段完成后才提交。</p>
<img src="copyloop-controls.png" alt="B64和B1吞吐以及实际core元数据构造次数">
<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对最强四对照</th><th>实际 core</th><th>core staging</th><th>行/解码token</th></tr>'''+table+'''</table>
<p>对照取 WFD8、LoopSpec 单/双草稿、CopyLoop 的 metadata 版本。尚未包括全部九个算法、Huginn R4 或正式 mixed64。
B1 使用开发输入第一条，B64 重复完整16条；B1复用B64物理arena。新实验共同为CopyLoop保留每请求80行，不能和之前49行arena的曲线当成同轮配对。
耗时含prefill，coda/head行只含解码。单次小幅差距不代表稳定优势。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直接备份校验</a> · <a href="../index.html">全部报告</a></p></html>''')
for x in rows:print(x['batch'],x['arm'],round(x['tokens_per_second'],3),x['recurrent_forwards'],x['core_metadata_stages'],round(x['rows_per_decode_token'],3))
print(json.dumps(rankings))
