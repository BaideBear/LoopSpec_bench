"""Audit fixed capacity/copy factorial and LoopFill execution controls."""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
paths = [ROOT/f'{i:03}.json.gz' for i in range(3)]
state = read_json(ROOT/'status.json')
assert state['stage'] == 'complete'
assert [x['verified_arms'] for x in state['terminal']] == [13]*3
assert len(audit(paths[0])) == 13
packets = [read_json(p) for p in paths[1:]]
assert [p['batch'] for p in packets] == [64, 1]
assert all(p['tokens'] == 128 for p in packets)
for field in ('model', 'code_commit', 'gpu_uuid', 'inputs_sha256', 'tokens'):
    assert len({p[field] for p in packets}) == 1
assert packets[1]['input_ids'] == packets[0]['input_ids'][:1]
rows, controls, factorial = [], {}, {}
for packet, path in zip(packets, paths[1:], strict=True):
    arms = packet['arms']; batch = packet['batch']
    for n in (8, 16):
        old, new = arms[f'loopfill{n}'], arms[f'loopfill{n}_quiet_metadata']
        for field in ('output_tokens','decoded_tokens','loop_steps','loop_rows','recurrent_forwards',
                      'max_forward_requests','max_width','mixed_forwards'):
            assert old['timing'][field] == new['timing'][field], (batch, n, field)
        assert old['physical_readout'] == new['physical_readout']
        for a,b in zip(old['timing']['requests'],new['timing']['requests'],strict=True):
            for field in ('request_id','input_sha256','output_sha256','output_tokens','loop_steps','loop_rows'):
                assert a[field] == b[field], (batch, n, field)
        controls[f'B{batch}-LoopFill{n}'] = dict(work_identical=True,
            throughput_change=new['tokens_per_second']/old['tokens_per_second']-1)
    candidates = [f'lowload_n{n}q{q}_quiet_metadata' for n in (3,16) for q in (0,4)]
    reference = arms[candidates[0]]['timing']['forest']
    for n in (3,16):
        for q in (0,4):
            label = f'lowload_n{n}q{q}_quiet_metadata'
            f = arms[label]['timing']['forest']
            assert f['config'] == dict(reference['config'], cells_per_request=n+1, prune_nodes=n)
            assert f['candidate_options'] == dict(reference['candidate_options'], suffix_budget=q)
    base_names = ['wavefront_quiet_metadata','loopspec_dual_cycle_metadata',
                  'copyloop_cycle_metadata','loopfill8_quiet_metadata','loopfill16_quiet_metadata']
    best = max(base_names, key=lambda a: arms[a]['tokens_per_second'])
    best_rate = arms[best]['tokens_per_second']
    factorial[str(batch)] = dict(best_measured_control=best, control_rate=best_rate,
        candidates={a:dict(rate=arms[a]['tokens_per_second'], relative_to_control=arms[a]['tokens_per_second']/best_rate)
                    for a in candidates})
    for row in audit(path):
        arm = arms[row['arm']]; t = arm['timing']; q = arm['quiet_execution']; f = t.get('forest')
        suffix = f['suffix'].values() if f else []
        row.update(relative_to_best_measured_control=row['tokens_per_second']/best_rate,
            same_execution_ar_speedup=row['tokens_per_second']/arms['ar_quiet_metadata']['tokens_per_second'],
            core_metadata_stages=t['recurrent_forwards']-q['mapping_shifts'],
            decode_coda_rows=arm['physical_readout']['coda_rows'],
            suffix_queries=sum(x['queries'] for x in suffix) if f else None,
            suffix_created=sum(x['created'] for x in suffix) if f else None,
            suffix_matched_progress=sum(x['matched_progress'] for x in suffix) if f else None,
            suffix_executed=sum(x['executed'] for x in suffix) if f else None,
            suffix_discarded=sum(x['discarded'] for x in suffix) if f else None)
        rows.append(row)
with (ROOT/'metrics.csv').open('w') as stream:
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',short_validation_arms=13,
    timed_development_arms=26,all_outputs_match_shared_ar=True,loopfill_execution_controls=controls,
    factorial=factorial,scope='Diverse16 development endpoints only; no frozen mixed64 or all-baseline SOTA',
    sources={p.name:sha256_file(p) for p in paths}),indent=2)+'\n')
labels = {'wavefront_quiet_metadata':'WFD8','loopspec_dual_cycle_metadata':'LoopSpec dual',
          'copyloop_cycle_metadata':'CopyLoop','loopfill8_quiet_metadata':'LoopFill N8',
          'loopfill16_quiet_metadata':'LoopFill N16',
          **{f'lowload_n{n}q{q}_quiet_metadata':f'Forest N{n} Q{q}' for n in (3,16) for q in (0,4)}}
fig,axes = plt.subplots(2,2,figsize=(13,10),layout='constrained')
for column,batch in enumerate((1,64)):
    chosen = [next(x for x in rows if x['batch']==batch and x['arm']==a) for a in labels]
    for ax,field,title in zip(axes[:,column],('tokens_per_second','recurrent_forwards'),
                              ('Output tokens / second','Actual recurrent forwards')):
        bars = ax.barh(list(labels.values()),[x[field] for x in chosen]); ax.invert_yaxis()
        ax.set_title(f'B{batch}: '+title); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
        ax.bar_label(bars,fmt='%.2f' if field=='tokens_per_second' else '%.0f',padding=3,fontsize=8)
        ax.set_xlim(0,max(x[field] for x in chosen)*1.2)
fig.suptitle('Huginn: fixed capacity / suffix factorial\nCommon optimized execution; 128 tokens/request; one timing per arm')
fig.savefig(ROOT/'capacity-copy.png',dpi=140); plt.close(fig)
table = ''.join(f"<tr><td>{x['batch']}</td><td>{x['arm']}</td><td>{x['tokens_per_second']:.3f}</td><td>{x['relative_to_best_measured_control']:.3f}</td><td>{x['recurrent_forwards']}</td><td>{x['rows_per_decode_token']:.3f}</td><td>{x['gamma']:.3f}</td></tr>" for x in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forest 候选容量与复制来源消融</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>候选容量 × 复制后缀：固定 2×2 消融</h1>
<p>13 个短验证臂与 26 个端点开发测速臂。所有结果通过共享 AR 与源码摘要审计。N=3/16、Q=0/4，固定 R8/R16/R24、单分支、c=0.7、共享 coda 与公共执行。动态预算尚未实现。</p>
<img src="capacity-copy.png" alt="B1和B64的吞吐与实际core次数">
<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对本轮最强对照</th><th>实际 core</th><th>行/解码token</th><th>γ</th></tr>'''+table+'''</table>
<p>B64重复16条开发输入，B1使用第一条并复用B64物理arena。全部方法共用每请求80行。耗时含prefill，coda/head计数仅含解码。
本轮五类对照包括WFD8、双草稿LoopSpec、CopyLoop、LoopFill N8/N16，不代表全部九个方法或正式mixed64。单次小幅差距不证明稳定优势。</p>
<p><a href="README.md">结论与限制</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="backup.json">直接备份</a> · <a href="../index.html">全部报告</a></p></html>''')
for row in rows:
    print(row['batch'],row['arm'],round(row['tokens_per_second'],3),row['recurrent_forwards'],
          round(row['rows_per_decode_token'],3),row['suffix_matched_progress'])
print(json.dumps(dict(controls=controls,factorial=factorial)))
