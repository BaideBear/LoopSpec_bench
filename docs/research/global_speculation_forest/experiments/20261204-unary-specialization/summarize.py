"""Report the finite implementation control without a full-baseline SOTA claim."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import read_json
from scripts.audit_forest_probe import audit

HERE = Path(__file__).resolve().parent
ORDER = ['ar', 'loopcache1', 'ouro_readout_unit', 'ouro_unary_split', 'ouro_unary_packed',
         'loopspec_dual', 'loopfill16']
CONTROLS = ('loopcache1', 'loopspec_dual', 'loopfill16')


def main():
    launch = read_json(HERE/'launch.json')
    terminal = read_json(HERE/'status.json')
    proof = read_json(HERE/'terminal-backup.json')
    assert terminal['stage'] == 'complete' and terminal['returncode'] == 0
    assert len(terminal['queue']['terminal']) == 2
    assert proof['readback_verified'] and proof['sha256'] == proof['readback_sha256']
    rows, comparisons = [], []
    for index, batch in enumerate((64, 1)):
        path = HERE/f'receipts/{index:03d}.json.gz'
        d = read_json(path)
        checked = audit(path)
        assert d['code_commit'] == launch['source_commit'] and d['gpu_uuid'] == launch['gpu_uuid']
        assert d['inputs_sha256'] == launch['inputs_sha256'] and d['model'] == 'ouro-1.4b'
        assert d['batch'] == batch and d['tokens'] == 128 and d['baseline_draft_depth'] == 1
        assert d['canonical_free_slots'] and d['order'] == ORDER and len(checked) == 7
        arms = d['arms']
        strongest = max(CONTROLS, key=lambda name: arms[name]['tokens_per_second'])
        unit = arms['ouro_readout_unit']['timing']
        for name in ('ouro_unary_split', 'ouro_unary_packed'):
            timing = arms[name]['timing']
            spec = timing['unary_specialization']
            assert spec['readout_depths'] == [1, 2, 3] and spec['candidates_beyond_root'] == 3
            assert not spec['suffix'] and not spec['target_wait']
            assert spec['packed'] == (name == 'ouro_unary_packed')
            assert all(unit[k] == timing[k] for k in (
                'recurrent_forwards', 'loop_rows', 'loop_steps', 'decoded_tokens'))
            comparisons.append(dict(batch=batch, arm=name, observed_work_matches_unit=True,
                relative_to_unit=arms[name]['tokens_per_second']/arms['ouro_readout_unit']['tokens_per_second'],
                relative_to_m1=arms[name]['tokens_per_second']/arms['loopcache1']['tokens_per_second'],
                relative_to_strongest_measured_control=arms[name]['tokens_per_second']/arms[strongest]['tokens_per_second']))
        for verified in checked:
            name = verified['arm']
            t = arms[name]['timing']
            rows.append(dict(batch=batch, method=name, tokens_per_second=verified['tokens_per_second'],
                speedup_vs_ar=verified['speedup'], strongest_measured_control=strongest,
                relative_to_strongest_measured_control=verified['tokens_per_second']/arms[strongest]['tokens_per_second'],
                core_forwards=t['recurrent_forwards'], actual_rows=t['loop_rows'], gamma=t['gamma'],
                actual_rows_per_decoded_token=t['loop_rows']/t['decoded_tokens'], exact=True))
    assert len(rows) == 14
    audit_result = dict(role='development_only_not_mixed64', formal_groups=0, timed_arms=14, all_exact=True,
        goal_complete=False, source_commit=launch['source_commit'], gpu_uuid=launch['gpu_uuid'],
        comparisons=comparisons, scope='Two observed development endpoints; PackLoop EOQ and the full nine baselines are not covered',
        attribution_limit='GPU aggregate work counters match; per-pass GPU prefixes and a separate host-time decomposition were not recorded')
    (HERE/'audit.json').write_text(json.dumps(audit_result, indent=2)+'\n')
    with (HERE/'metrics.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    fields = ('tokens_per_second', 'relative_to_strongest_measured_control', 'actual_rows_per_decoded_token')
    for name in ORDER:
        data = sorted((r for r in rows if r['method'] == name), key=lambda r: r['batch'])
        for ax, field in zip(axes, fields):
            ax.plot([r['batch'] for r in data], [r[field] for r in data], marker='o', label=name)
    for ax, title in zip(axes, ('Output tokens / second', 'Relative to strongest measured control', 'Actual loop rows / decoded token')):
        ax.set_xscale('log', base=2); ax.set_xticks([1, 64], ['1', '64']); ax.set_xlabel('Batch size')
        ax.set_title(title, fontsize=10); ax.grid(alpha=.2)
    axes[1].axhline(1, color='black', ls='--'); axes[0].legend(fontsize=7)
    fig.suptitle('Ouro unary implementation controls — development endpoints only, no middle tiers measured')
    fig.savefig(HERE/'performance.png', dpi=140); plt.close(fig)
    table = ''.join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.2f}</td><td>{r["speedup_vs_ar"]:.3f}</td><td>{r["relative_to_strongest_measured_control"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td></tr>' for r in rows)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单路径Forest线性执行控制</title><style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style>
<h1>同单路径策略的线性执行：大batch小幅领先，低batch不足</h1>
<p>Ouro-1.4B、B64/B1共14臂，全部逐token匹配共同SGLang AR，无OOM。每臂只计时一次；128输出、排除warmup4，同卡同输入同arena。开发输入v1已观察，正式64次覆盖为0。</p>
<p>B64 split为953.14 token/s，比同轮M1的931.05高2.37%，比原unit Forest高5.50%；三种unit/线性控制的总core与计算行数为267/35320。packed标记控制882.36，未改善吞吐。B1 split为25.36，落后LoopFill16的37.85约32.99%。不能把这个端点改善推广成全档位候选。</p>
<p>CPU逐pass前缀轨迹已核对，GPU只记录总工作计数与输出，不把它们冒充完整逐pass GPU轨迹或独立主机开销剖析。尚未覆盖中间batch、PackLoop EOQ及全部九个对手，也未完成冻结64次，因此没有整体SOTA结论。</p>
<img src="performance.png" alt="开发端点吞吐、相对强对照与实际工作量">
<table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对AR</th><th>相对已测最强对照</th><th>core</th><th>实际行</th></tr>'''+table+'''</table>
<p><a href="metrics.csv">CSV</a> · <a href="audit.json">终态审计与归因边界</a> · <a href="README.md">解释与限制</a> · <a href="terminal-backup.json">服务器备份GET校验</a> · <a href="../index.html">实验索引</a></p></html>''')
    print(json.dumps(audit_result))


if __name__ == '__main__': main()
