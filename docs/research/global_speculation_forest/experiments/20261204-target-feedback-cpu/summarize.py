"""Synthetic work counts only; deliberately no token/s or speedup claim."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import ROOT,read_json

HERE=Path(__file__).resolve().parent


def main():
    packet=read_json(HERE/'work-probe.json.gz')
    assert packet['real_gpu_measurements']==packet['timed_arms']==packet['formal_groups']==0
    for name,checksum in packet['source_files_sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==checksum
    rows=packet['rows'];assert len(rows)==30 and all(r['exact'] for r in rows)
    metrics=[];shared_reductions=0
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for i,model in enumerate(('ouro-toy','huginn-toy')):
        suffix='_ouro' if model=='ouro-toy' else ''
        base='load_joint16_ouro' if suffix else 'load_single16_middle12_copy8_quiet_metadata'
        methods=[base,*['target_feedback_'+s+suffix for s in ('raw','shared','request')],
                 'target_feedback_shared_equal'+suffix]
        for batch in (1,4,16):
            group={r['method']:r for r in rows if r['model']==model and r['batch']==batch}
            assert set(group)==set(methods)
            reference=group[base]
            raw=group['target_feedback_raw'+suffix]
            assert all(reference[k]==raw[k] for k in ('core_forwards','actual_rows','longest_request_steps','physical_trace_sha256','work'))
            shared_reductions+=group['target_feedback_shared'+suffix]['core_forwards']<reference['core_forwards']
            for name in methods:
                row=group[name];feedback=row['feedback']
                if feedback is not None:
                    for state in [feedback['shared'],*feedback['requests'].values()]:
                        assert state['labels']==state['label_updates']-state['conflicting_duplicates']
                        assert sum(b['labels'] for b in state['bins'])==state['labels']
                        assert sum(b['hits'] for b in state['bins'])==state['hits']
                        assert state['retained_label_keys']<=state['maximum_labels']
                    assert all(w['root_completed']==row['depth'] and w['checkpoint']<row['depth']
                               for w in feedback['label_witnesses'])
                metrics.append(dict(model=model,batch=batch,method=name,core_forwards=row['core_forwards'],
                    actual_rows=row['actual_rows'],longest_request_steps=row['longest_request_steps'],
                    core_ratio_to_base=row['core_forwards']/reference['core_forwards'],
                    row_ratio_to_base=row['actual_rows']/reference['actual_rows'],exact=True))
        for name,title in zip(methods,('base','bookkeeping','shared feedback','per-request feedback','shared feedback / equal quotas')):
            data=[r for r in metrics if r['model']==model and r['method']==name]
            for ax,field in zip(axes[i],('core_forwards','actual_rows')):
                ax.plot([r['batch'] for r in data],[r[field] for r in data],'o-',label=title)
                ax.set_xscale('log',base=2);ax.set_xticks([1,4,16],['1','4','16']);ax.set_xlabel('Synthetic batch size');ax.grid(alpha=.2)
        axes[i,0].set_title(model+': synthetic core forwards');axes[i,1].set_title(model+': synthetic computed rows')
        axes[i,0].legend(fontsize=8)
    assert shared_reductions==0
    fig.suptitle('CPU causal work probe: no GPU timing and no SOTA conclusion')
    fig.savefig(HERE/'synthetic-work.png',dpi=140);plt.close(fig)
    with (HERE/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]),lineterminator='\n');writer.writeheader();writer.writerows(metrics)
    audit=dict(status='verified_synthetic_work_only',configurations=30,raw_control_physical_traces_match=True,
        shared_feedback_core_reductions=shared_reductions,gpu_measurements=0,timed_arms=0,formal_groups=0,goal_complete=False,
        mechanism='Only verified committed-root feedback; output/KV correctness additionally checked with a small real tensor model',
        limitation='Synthetic oracle confidence is not the real model distribution. No throughput, latency, or real-model acceptance improvement follows.')
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    table=''.join(f'<tr><td>{r["model"]}</td><td>{r["batch"]}</td><td>{r["method"]}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["core_ratio_to_base"]:.3f}</td></tr>' for r in metrics)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Target反馈排序：CPU机制检查</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}.note{background:#fff0d8;padding:16px}</style><h1>已提交target反馈：因果正确，串行收益尚未成立</h1><p class="note">本页只有CPU合成oracle的工作量：30种配置、模拟128输出。没有GPU测速、token/s、正式64次或SOTA成绩。两种toy模型不是Ouro/Huginn真实权重。</p><p>纯记账控制逐Lane、提交、丢弃和工作计数与原控制一致。跨请求共享反馈在六种场景均未减少core；逐请求反馈与等额预算的局部计数变化也不能当作共享反馈带来的实际速度收益。当前不据此新增GPU队列或推广正式候选。</p><img src="synthetic-work.png" alt="CPU合成core与实际行计数，不是速度"><table><tr><th>oracle</th><th>B</th><th>控制</th><th>core</th><th>行</th><th>core比值</th></tr>'''+table+'''</table><p>标签来自完整target确认的当前根；错误前缀的target不训练、剪枝预测只计删失。同前缀重复预测去重，冲突标签隔离并撤销原贡献，证据按真实输出位置和前缀摘要取样保存。分数是排序启发式，不是已校准的接受概率。</p><p><a href="README.md">算法、限制与下一步</a> · <a href="metrics.csv">工作量CSV</a> · <a href="audit.json">审计</a> · <a href="work-probe.json.gz">压缩原始记录</a> · <a href="../index.html">全部实验</a></p></html>''')
    print(json.dumps(audit))


if __name__=='__main__':main()
