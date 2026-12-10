"""Audit actual atomic-cycle work separately from scheduler quiet compression."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
paths=[ROOT/'000.json.gz',ROOT/'001.json.gz']
status=read_json(ROOT/'status.json')
assert status['stage']=='complete' and [r['verified_arms'] for r in status['terminal']]==[11,11]
assert len(audit(paths[0]))==11
r=read_json(paths[1]);rows=audit(paths[1]);assert len(rows)==11 and r['batch']==64 and r['tokens']==128
comparisons={}
for baseline in ('loopspec','loopspec_dual'):
    old=r['arms'][baseline];t0=old['timing']
    for mode in ('serial','metadata'):
        arm=r['arms'][baseline+'_cycle_'+mode];t=arm['timing']
        fields=('output_tokens','decoded_tokens','loop_steps','loop_rows','recurrent_forwards',
                'max_forward_requests','max_frontier_rows')
        for field in fields:
            if field in t0:assert t0[field]==t[field],(baseline,mode,field)
        assert old['physical_readout']==arm['physical_readout']
        for a,b in zip(t0['requests'],t['requests'],strict=True):
            for field in ('request_id','input_sha256','output_sha256','output_tokens','loop_steps','loop_rows'):
                assert a[field]==b[field],(baseline,mode,field)
        comparisons[baseline+'_'+mode]=dict(rate_change=arm['tokens_per_second']/old['tokens_per_second']-1,
            recurrent_forwards=t['recurrent_forwards'],atomic_cycles=t['atomic_cycles'],
            physical_bulk=arm['quiet_execution'])
ar=r['arms']['ar_quiet_metadata']['tokens_per_second']
for row in rows:
    arm=r['arms'][row['arm']];t=arm['timing'];q=arm['quiet_execution']
    row.update(same_execution_ar_speedup=row['tokens_per_second']/ar,
        decode_coda_rows=arm['physical_readout']['coda_rows'],
        decode_vocabulary_rows=arm['physical_readout']['vocabulary_rows'],
        core_metadata_stages=t['recurrent_forwards']-q['mapping_shifts'],
        atomic_scheduler_steps=t.get('atomic_cycles',{}).get('scheduler_steps'),
        atomic_bulk_forwards=t.get('atomic_cycles',{}).get('bulk_forwards'))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=11,
    timed_development_arms=11,all_outputs_match_shared_ar=True,
    actual_core_coda_and_request_work_identical_within_execution_pairs=True,
    scope='Huginn B64 development only; same arena, one timing per arm; not formal mixed64 or all-baseline SOTA',
    comparisons=comparisons,sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels={'wavefront_quiet_metadata':'WFD8 metadata','loopspec':'LoopSpec original',
    'loopspec_cycle_serial':'LoopSpec serial','loopspec_cycle_metadata':'LoopSpec metadata',
    'loopspec_dual':'Dual original','loopspec_dual_cycle_serial':'Dual serial',
    'loopspec_dual_cycle_metadata':'Dual metadata',
    'feedback3r81624raw_shared_events_quiet_metadata':'Global R8/16/24',
    'feedback3r81624rawlocal_shared_events_quiet_metadata':'Local R8/16/24'}
values=[next(x for x in rows if x['arm']==key) for key in labels]
fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
for ax,field,title in zip(axes.flat,('tokens_per_second','recurrent_forwards','core_metadata_stages','rows_per_decode_token'),
                         ('Output tokens / second','Actual recurrent core calls','Actual core metadata stages','Executed rows / decode token')):
    bars=ax.barh(list(labels.values()),[v[field] for v in values])
    ax.invert_yaxis();ax.set_xlabel(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8);ax.set_xlim(0,max(v[field] for v in values)*1.18)
fig.suptitle('Huginn B64: equal core execution reuse for LoopSpec single/dual and R24 Forest\nDiverse16 development prompts, 128 tokens/request; one timing per arm')
fig.savefig(ROOT/'atomic-cycle.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{x['arm']}</td><td>{x['tokens_per_second']:.3f}</td><td>{x['same_execution_ar_speedup']:.3f}</td><td>{x['recurrent_forwards']}</td><td>{x['core_metadata_stages']}</td><td>{x['rows_per_decode_token']:.3f}</td></tr>" for x in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LoopSpec 原子周期执行复用对照</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Huginn B64：LoopSpec 单／双草稿执行复用</h1><p>11 臂短验证与 11 臂开发测速均匹配同卡共享 AR。各 LoopSpec 配对保持实际 core 次数、解码 coda/head 行、每请求执行量和输出一致。
serial 复用连续 hidden，metadata 进一步复用 KV 路径元数据。周期末尾仍按原算法读出并提交。</p>
<img src="atomic-cycle.png" alt="吞吐、实际core次数、元数据构造和执行行数对比">
<table><tr><th>方法</th><th>token/s</th><th>× metadata AR</th><th>实际 core</th><th>core staging</th><th>行/解码token</th></tr>'''+table+'''</table>
<p>所有耗时含 prefill；物理 coda/head 行计数只含解码。真实 core 次数不因执行复用减少。
结果限本轮开发批；CopyLoop 多链分阶段前沿、PackLoop 原生链打包的对应复用尚未实现，不能宣称所有基线同等覆盖或正式 mixed64 达标。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直接备份校验</a> · <a href="../index.html">全部报告</a></p></html>''')
for x in rows:print(x['arm'],round(x['tokens_per_second'],3),x['recurrent_forwards'],x['core_metadata_stages'],round(x['rows_per_decode_token'],3))
