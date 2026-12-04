"""Verify the finite exact-gap controls before rendering their measurements."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import read_json, digest
from scripts.audit_forest_probe import audit

HERE = Path(__file__).resolve().parent
BASE = 'ouro_exclusive_stock'
EXCLUSIVE = 'ouro_exclusive'
GATHER = EXCLUSIVE + '_gather'
HOLD = EXCLUSIVE + '_hold0125'
LABELS = {'ar': 'SGLang AR', 'loopcache1': 'LoopCache M1', BASE: 'Forest stock / Q0', EXCLUSIVE: 'Forest exclusive',
          GATHER: 'Exclusive + early gather', HOLD: 'Exclusive + early hold'}


def check_events(forest, margin):
    assert forest['config']['incumbent_compare'] is True
    assert forest['config']['incumbent_margin'] == margin
    for rid, counts in forest['incumbent_feedback'].items():
        events = forest['incumbent_events'][rid]
        assert counts['reads'] == counts['stale'] + counts['agreements'] + counts['disagreements']
        assert counts['disagreements'] == counts['held'] + counts['allowed'] == len(events)
        assert counts['disagreements'] == sum(counts['gap_' + k + '_margin'] for k in ('below', 'at', 'above'))
        assert counts['held'] == sum(e['held'] for e in events)
        assert counts['invested_loops_at_hold'] == sum(e['child_loops_at_readout'] for e in events if e['held'])
        for e in events:
            assert e['parent'][0] == e['child'][0] == rid and e['checkpoint'] in (2, 3)
            assert math.isfinite(e['gap']) and e['gap'] >= 0 and e['old_token'] != e['new_token']
            assert e['old_top2_rank'] in (None, 2)
            assert forest['config']['incumbent_min_completed'] <= e['child_loops_at_plan'] < e['checkpoint']
            assert e['child_loops_at_readout'] >= 1
            assert e['child_loops_at_plan'] <= e['child_loops_at_readout'] <= e['child_loops_at_plan'] + 1
            assert e['held'] == (margin is not None and e['gap'] < margin)
            assert e['diagnostic_margin'] == (.125 if margin is None else margin)
            assert e['target_token'] is not None or e['parent_discarded_before_target']
            assert not (e['target_token'] is not None and e['parent_discarded_before_target'])


def main():
    status = read_json(HERE / 'status.json')
    proof = read_json(HERE / 'terminal-backup.json')
    launch = read_json(HERE / 'launch.json')
    assert status['stage'] == 'complete' and status['returncode'] == 0
    assert len(status['queue']['terminal']) == 2
    assert proof['readback_verified'] and proof['sha256'] == proof['readback_sha256']
    rows, comparisons = [], []
    for task, batch in enumerate((32, 64)):
        path = HERE / 'receipts' / f'{task:03d}.json.gz'
        packet = read_json(path); verified = audit(path)
        assert packet['code_commit'] == launch['source_commit']
        assert packet['gpu_uuid'] == launch['gpu_uuid'] and packet['model'] == 'ouro-1.4b'
        assert packet['batch'] == batch and packet['tokens'] == 128
        assert packet['inputs_sha256'] == launch['inputs_sha256']
        assert packet['order'] == ['ar', 'loopcache1', BASE, EXCLUSIVE, GATHER, HOLD]
        timing = {name: arm['timing'] for name, arm in packet['arms'].items()}
        stock, exclusive, gather, hold = (timing[n] for n in (BASE, EXCLUSIVE, GATHER, HOLD))
        # Exact gather must not alter the policy's actual work or its measured
        # pruning/commit-related diagnostics. CPU tests also compare every Lane.
        for key in ('recurrent_forwards', 'loop_rows', 'loop_steps', 'decoded_tokens'):
            assert exclusive[key] == gather[key], key
        for key in ('work', 'generation', 'suffix', 'readout_gates'):
            assert digest(exclusive['forest'][key]) == digest(gather['forest'][key]), key
        assert digest(exclusive['forest']['pruning']['trace']) == digest(gather['forest']['pruning']['trace'])
        for name, margin in ((GATHER, None), (HOLD, .125)):
            check_events(timing[name]['forest'], margin)
        for row in verified:
            name = row['arm']; t = timing[name]
            events = [e for es in t.get('forest', {}).get('incumbent_events', {}).values() for e in es]
            counts = t.get('forest', {}).get('incumbent_feedback', {})
            rows.append(dict(batch=batch, method=name, tokens_per_second=row['tokens_per_second'],
                speedup_vs_ar=row['speedup'], relative_to_m1=row['tokens_per_second'] / packet['arms']['loopcache1']['tokens_per_second'],
                core_forwards=t['recurrent_forwards'], actual_rows=t['loop_rows'], gamma=t['gamma'],
                comparisons=sum(s['reads'] for s in counts.values()), held=sum(e['held'] for e in events),
                target_kept_old=sum(e['target_token'] == e['old_token'] for e in events),
                target_chose_new=sum(e['target_token'] == e['new_token'] for e in events),
                unobserved_target=sum(e['target_token'] is None for e in events), exact=True))
        rates = {n: a['tokens_per_second'] for n, a in packet['arms'].items()}
        held_events = [e for es in hold['forest']['incumbent_events'].values() for e in es if e['held']]
        comparisons.append(dict(batch=batch, gather_only_same_observed_policy_work=True,
            exclusive_vs_stock=rates[EXCLUSIVE]/rates[BASE], hold_vs_exclusive=rates[HOLD]/rates[EXCLUSIVE],
            exclusive_saved_rows_vs_stock=stock['loop_rows']-exclusive['loop_rows'],
            exclusive_saved_forwards_vs_stock=stock['recurrent_forwards']-exclusive['recurrent_forwards'],
            hold_vs_stock=rates[HOLD] / rates[BASE], hold_vs_gather=rates[HOLD] / rates[GATHER],
            hold_vs_m1=rates[HOLD] / rates['loopcache1'],
            saved_rows_vs_gather=gather['loop_rows'] - hold['loop_rows'],
            saved_forwards_vs_gather=gather['recurrent_forwards'] - hold['recurrent_forwards'],
            held_events=len(held_events),held_target_kept_old=sum(e['target_token']==e['old_token'] for e in held_events),
            held_target_chose_new=sum(e['target_token']==e['new_token'] for e in held_events),
            held_target_unobserved=sum(e['target_token'] is None for e in held_events)))
    assert len(rows) == 12
    with (HERE / 'metrics.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    report = dict(role='development_only_not_mixed64', formal_groups=0, timed_arms=12, all_exact=True,
                  goal_complete=False, source_commit=launch['source_commit'], comparisons=comparisons,
                  decision='Development only: assess row savings and serial forwards together before any frozen64 promotion')
    (HERE / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    for method, label in LABELS.items():
        data = [r for r in rows if r['method'] == method]
        for ax, key in zip(axes, ('tokens_per_second', 'core_forwards', 'actual_rows')):
            ax.plot([r['batch'] for r in data], [r[key] for r in data], marker='o', label=label)
    for ax, title in zip(axes, ('Output tokens / second', 'Serial core forwards', 'Actually computed loop rows')):
        ax.set_title(title); ax.set_xlabel('Batch size'); ax.set_xticks([32, 64]); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); fig.suptitle('Ouro exclusive branches and early feedback — once per arm, not frozen64')
    fig.savefig(HERE / 'performance.png', dpi=150); plt.close(fig)
    table = ''.join(f'<tr><td>{r["batch"]}</td><td>{LABELS[r["method"]]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["held"]}</td></tr>' for r in rows)
    findings = ''.join(f'<li>B{c["batch"]}：hold/原Forest={c["hold_vs_stock"]:.4f}，hold/只gather={c["hold_vs_gather"]:.4f}，hold/M1={c["hold_vs_m1"]:.4f}；相对只gather少算{c["saved_rows_vs_gather"]}行、少{c["saved_forwards_vs_gather"]}次core forward。</li>' for c in comparisons)
    (HERE / 'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>已有子精确差值对照</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.note{background:#eef4fb;padding:16px}</style><h1>Ouro精确已有子差值：开发对照</h1><p>两个batch各一次、共12计时臂，全部匹配同卡全深度SGLang AR。输出128、warmup4排除、同任务共同arena与空闲槽位。CPU已核对只gather与互斥控制的逐Lane轨迹，GPU收据再次核对实际行、forward、生成、工作守恒与剪枝诊断一致。</p><p class="note">这是此前已观测的开发输入，不属于固定64次验收或盲测。只gather对照也包含事件记账，其相对互斥控制的差距代表新增比较路径的总成本，不是单独gather kernel时间。每臂一次，没有方差估计。额外投入loop不是已证明节省量；按实际总行数与端到端吞吐判断。</p><ul>''' + findings + '''</ul><img src="performance.png" alt="B32与B64吞吐、串行forward及实际行数"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>core</th><th>实际行</th><th>hold事件</th></tr>''' + table + '''</table><p>旧子rank3时使用真实旧子的logit差值；gap=0.125允许挑战，hold只持续一个检查点，必须确认计划中的已有子实际执行过首个loop；互斥控制在下一共享执行前删除落选分支。完整target始终决定提交。未观察到target的被剪父节点单独记账，不当作接受或否决证据。没有SOTA结论。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="terminal-backup.json">服务器备份回读</a> · <a href="README.md">计划与CPU证据</a> · <a href="../index.html">全部报告</a></p></html>''')
    print(json.dumps(report))


if __name__ == '__main__': main()
