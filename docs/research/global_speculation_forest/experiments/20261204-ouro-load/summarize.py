"""Audit two Ouro endpoint screens with model-specific R1/R2/R3 feedback."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
models=('ouro-1.4b','ouro-2.6b');rows=[];rankings={};sources={}
for model in models:
    directory=ROOT/model;state=read_json(directory/'status.json')
    assert state['stage']=='complete' and [x['verified_arms'] for x in state['terminal']]==[11]*3
    assert len(audit(directory/'000.json.gz'))==11
    packets=[read_json(directory/f'{i:03}.json.gz') for i in (1,2)]
    assert [p['batch'] for p in packets]==[64,1]
    assert packets[1]['input_ids']==packets[0]['input_ids'][:1]
    assert packets[1]['resident_worker']['physical_arena']==packets[0]['resident_worker']['physical_arena']
    for i,p in enumerate(packets,1):
        assert p['model']==model and p['tokens']==128 and p['baseline_draft_depth']==1
        path=directory/f'{i:03}.json.gz';arms=p['arms'];batch=p['batch']
        controls=('wavefront','loopspec_dual','copyloop','loopcache1','loopfill16')
        best=max(controls,key=lambda a:arms[a]['tokens_per_second']);rate=arms[best]['tokens_per_second']
        key=f'{model}/B{batch}';rankings[key]=dict(best_control=best,control_rate=rate,
            global_rate=arms['load_joint16_ouro']['tokens_per_second'],
            global_ratio=arms['load_joint16_ouro']['tokens_per_second']/rate,
            local_rate=arms['load_joint16local_ouro']['tokens_per_second'],
            local_ratio=arms['load_joint16local_ouro']['tokens_per_second']/rate)
        for row in audit(path):
            t=arms[row['arm']]['timing'];f=t.get('forest');load=f.get('load_control') if f else None
            if row['arm'].endswith('_ouro'):
                assert f['draft_depths']==[1,2,3] and not f['config']['share_readout_cache']
            row.update(model=model,relative_to_best_measured_control=row['tokens_per_second']/rate,
                suffix_enabled_prepares=load['suffix_enabled_prepares'] if load else None,
                minimum_active=min(x['active'] for x in load['transitions']) if load else None)
            rows.append(row)
    for i in range(3):sources[f'{model}/{i:03}.json.gz']=sha256_file(directory/f'{i:03}.json.gz')
with (ROOT/'metrics.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',timed_development_arms=44,short_validation_arms=22,
    all_outputs_match_shared_ar=True,rankings=rankings,sources=sources,
    scope='Two model B64/B1 development endpoints only; no all-baseline mixed64 claim'),indent=2)+'\n')
labels={'wavefront':'WFD1','loopspec_dual':'LoopSpec dual','copyloop':'CopyLoop','loopcache1':'LoopCache M1',
    'loopfill16':'LoopFill N16','feedback4r123zero':'Previous N4 feedback','lowload_n3q0_ouro':'Static N3 Q0',
    'lowload_n16q4_ouro':'Static N16 Q4','load_joint16_ouro':'Online global','load_joint16local_ouro':'Online local'}
fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
for column,model in enumerate(models):
    for ax,batch in zip(axes[:,column],(64,1)):
        selected=[next(r for r in rows if (r['model'],r['batch'],r['arm'])==(model,batch,a)) for a in labels]
        bars=ax.barh(list(labels.values()),[r['tokens_per_second'] for r in selected]);ax.invert_yaxis()
        ax.set_title(f'{model} B{batch}');ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
        ax.set_xlim(0,max(r['tokens_per_second'] for r in selected)*1.16);ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('Output tokens / second')
fig.suptitle('Ouro load control: R1/R2/R3, target depth 4\nSame GPU / input / arena within each model; 128 tokens; one timing per arm')
fig.savefig(ROOT/'ouro-load-controls.png',dpi=140);plt.close(fig)
table=''.join(f"<tr><td>{r['model']}</td><td>{r['batch']}</td><td>{r['arm']}</td><td>{r['tokens_per_second']:.3f}</td><td>{r['relative_to_best_measured_control']:.3f}</td><td>{r['recurrent_forwards']}</td></tr>" for r in rows)
(ROOT/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ouro 在线负载控制</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#1f2937}img{max-width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}</style>
<h1>Ouro-1.4B / 2.6B：B64 与 B1</h1><p>44 个开发测速臂、22 个短验证臂全部匹配共享AR。
在线规则沿用max(3A,16)候选总预算、A≤2启用复制，读出改为R1/R2/R3，全深度T=4；不使用Huginn专用coda/bulk路径。</p>
<img src="ouro-load-controls.png" alt="两个Ouro模型在B64与B1的强对照吞吐比较">
<table><tr><th>模型</th><th>B</th><th>方法</th><th>token/s</th><th>相对最强五对照</th><th>实际 core</th></tr>'''+table+'''</table>
<p>B64重复Diverse16四份，B1取第一条且复用本模型B64物理arena。每个模型在同一GPU上使用同输入和统一arena逐臂计时，B1仅一条开发输入。
对照为WFD、双草稿LoopSpec、CopyLoop、LoopCache M1、LoopFill N16，不包含全部九个算法或正式mixed64。</p>
<p><a href="README.md">结论与边界</a> · <a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="ouro-1.4b/backup.json">1.4B备份</a> · <a href="ouro-2.6b/backup.json">2.6B备份</a> · <a href="../index.html">全部报告</a></p></html>''')
print(json.dumps(rankings,indent=2))
