"""Keep actual admission/borrowing evidence separate from throughput benefit."""
import csv,json,subprocess
from hashlib import sha256
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import ROOT,read_json,digest
from scripts.audit_forest_probe import audit

HERE=Path(__file__).resolve().parent


def main():
    proof=read_json(HERE/'terminal-backup.json')
    assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
    terminal=read_json(HERE/'status.json')
    assert terminal['stage']=='complete' and terminal['returncode']==0 and len(terminal['queue']['terminal'])==3
    rows=[];counters=[]
    for task in range(3):
        path=HERE/'receipts'/f'{task:03d}.json.gz';packet=read_json(path);verified=audit(path)
        assert packet['code_commit'].startswith('08f4721')
        for name,checksum in packet['sources'].items():
            assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{packet["code_commit"]}:{name}'])).hexdigest()==checksum
        strongest='loopfill16' if packet['batch']==1 else 'loopcache1'
        best=packet['arms'][strongest]['tokens_per_second']
        for row in verified:
            name=row['arm'];t=packet['arms'][name]['timing'];a=t.get('narrow_admission',{})
            rows.append(dict(task=task,batch=packet['batch'],tokens_per_request=packet['tokens'],method=name,
                tokens_per_second=row['tokens_per_second'],speedup_vs_ar=row['speedup'],
                relative_to_control=row['tokens_per_second']/best,strongest_control=strongest,
                core_forwards=t['recurrent_forwards'],actual_rows=t['loop_rows'],gamma=t['gamma'],
                rows_per_decoded_token=t['loop_rows_per_decoded_token'],
                existing_cells=a.get('existing_cells'),admitted_nodes=a.get('admitted_nodes'),
                proposed_nodes=a.get('proposed_nodes'),declined_nodes=a.get('declined_nodes'),
                expansion_cells=a.get('expansion_cells'),borrowing_passes=a.get('borrowing_passes'),exact=True))
            if a:counters.append(dict(task=task,method=name,state={k:v for k,v in a.items() if k!='trace'},trace_events=len(a['trace']),trace_sha256=digest(a['trace'])))
        if packet['batch']==1:
            local=packet['arms']['chain_admit_local3']['timing'];glob=packet['arms']['chain_admit_global3']['timing']
            for k in ('recurrent_forwards','loop_rows','loop_steps'):assert local[k]==glob[k]
    assert len(rows)==21
    with (HERE/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    findings=dict(role='development_only_not_mixed64',formal_groups=0,timed_arms=21,all_exact=True,
        source_commit=packet['code_commit'],goal_complete=False,counters=counters,
        findings=['Global B64 performs37 actual borrowing passes but888.812 < LC938.278 token/s.',
          'Admission avoids execution pauses; existing paths may exceed3A, explicitly recorded.',
          'B64 global core269 vsLC268, rows35838 vs35556; fewer suffix rows do not beat the simpler pipeline.',
          'B1 global/local have identical model work and no borrowing; both remain below LoopFill.',
          'Do not expand this candidate to formal64. B32/16-token is short validation only.'])
    (HERE/'audit.json').write_text(json.dumps(findings,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(17,5.5),layout='constrained')
    for task,ax in enumerate(axes):
        data=[r for r in rows if r['task']==task]
        ax.barh([r['method'] for r in data],[r['tokens_per_second'] for r in data],color=['#ce6c36' if r['method'].startswith('chain_admit') else '#397daf' for r in data])
        ax.set_title(f"B{data[0]['batch']}/{data[0]['tokens_per_request']} tokens"+(' (short validation)' if task==0 else ''))
        ax.set_xlabel('Output tokens / second');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Confidence admission without execution stalls — finite development controls')
    fig.savefig(HERE/'performance.png',dpi=150);plt.close(fig)
    data=[r for r in rows if r['batch']==64 and r['method'] not in ('ar','loopfill16')]
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,key,title in zip(axes,('core_forwards','actual_rows'),('Serial core forwards','Actually computed rows')):
        ax.barh([r['method'] for r in data],[r[key] for r in data]);ax.set_title(title);ax.grid(axis='x',alpha=.2)
    fig.suptitle('B64: no stalls, but no reduction in serial rounds versus M1')
    fig.savefig(HERE/'work.png',dpi=150);plt.close(fig)
    table=''.join(f'<tr><td>{r["batch"]}/{r["tokens_per_request"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["borrowing_passes"]}</td></tr>' for r in rows)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>跨请求置信度准入</title><style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}th,td{padding:9px;border-bottom:1px solid #ddd}.note{background:#fff1db;padding:16px}</style><h1>候选准入避免暂停，但尚未超过M1</h1><p>源码08f4721，GPU6；21计时臂全部逐token匹配共享SGLang AR，无OOM。每臂一次，同任务同arena、统一空闲槽位。GPU7的Huginn冻结B4对照保持原样；两卡并发。没有新校准、HF AR或正式样本重抽。</p><p class="note">B64全局准入888.812 token/s、等分911.997；同轮LC938.278、原窄链903.789、保护前缀884.301。全局准入发生37次真实借用，但core269仍高于LC268，实际行35838仍多于LC35556。比原窄链少算行，不等于超过更简单的M1。本候选不扩大正式64次测试。</p><img src="performance.png" alt="三项开发对照吞吐"><img src="work.png" alt="B64实际core和行"><table><tr><th>B/tokens</th><th>方法</th><th>token/s</th><th>core</th><th>实际行</th><th>真实借用pass</th></tr>'''+table+'''</table><p>准入排名是后缀频率×已有路径跨深度winner排名，不是校准接受概率。所有已开始路径必须继续推进，名义3A预算被既有节点超过时如实记录carry，且不再接纳新候选。无剩余空间时不查询，declined只统计已查询的候选，不能解释成全部潜在后缀。只有新接纳导致请求超过自有份额才记借用。所有提交仍由完整target和祖先一致性验证决定。</p><p>B32/16-token是短验证，不与128-token点连接性能曲线。B1全局/等分模型工作相同、无借用，均未接近LoopFill。本报告只有开发输入；单次测量不提供方差或整体SOTA保证。54项干净快照与A800 CPU检查通过，实际GPU收据再核验全部源码、计算行和守恒。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与计数</a> · <a href="terminal-backup.json">服务器直传回读</a> · <a href="README.md">结论</a> · <a href="../index.html">全部实验</a></p></html>''')
    print(json.dumps(dict(timed_arms=21,all_exact=True,formal_groups=0)))


if __name__=='__main__':main()
