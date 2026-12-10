"""Verify actual borrowed computation separately from ambiguity permissions."""
import csv
import json
from math import exp, isfinite, nextafter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json, digest
from scripts.audit_forest_probe import audit

HERE = Path(__file__).resolve().parent
UNIT, ZERO, LOCAL, GLOBAL = 'ouro_readout_unit', 'ambiguity_zero3', 'ambiguity_local3', 'ambiguity_global3'
LABELS = {'ar': 'SGLang AR', 'loopcache1': 'LoopCache M1', UNIT: 'Unary / no comparisons',
          ZERO: 'Exact comparison / zero margin', LOCAL: 'Local ambiguity N3', GLOBAL: 'Global ambiguity 3A'}


def check_ambiguity(f, timing, batch, margin, allocation):
    assert f['draft_score_kind'] == 'unit_primary_and_exp_exact_logit_gap_proxy'
    assert f['ambiguity_margin'] == margin and f['config']['allocation'] == allocation
    assert f['config']['prune_nodes'] == 3 and f['config']['min_confidence'] == 1e-300
    assert f['candidate_options']['suffix_budget'] == 0
    b = f['ambiguity_budget']
    assert b['steps'] == b['executed_passes'] == timing['recurrent_forwards']
    assert b['borrowing_passes'] == b['executed_borrowing_passes']
    assert b['borrowed_optional_nodes'] == b['executed_borrowed_cells']
    assert b['optional_candidate_steps'] == b['executed_optional_cells']
    assert 0 <= b['executed_borrowed_cells'] <= b['executed_optional_cells'] <= timing['loop_rows']
    if allocation == 'independent' or margin == 0:
        assert b['executed_borrowed_cells'] == b['executed_borrowing_passes'] == 0
    if margin == 0: assert b['executed_optional_cells'] == 0
    borrowed_events = []
    for t in b['trace']:
        assert 1 <= t['step'] <= b['steps'] and 1 <= t['active'] <= batch
        assert t['budget'] == 3*t['active'] and len(t['per_request']) == t['active']
        assert t['all_primary_paths_preserved'] and set(t['primary']) == set(t['per_request'])
        assert all(0 <= t['primary'][k] <= min(3, n) for k, n in t['per_request'].items())
        assert sum(t['per_request'].values()) <= t['budget']
        assert t['optional'] == sum(t['per_request'].values()) - sum(t['primary'].values())
        assert t['borrowed'] == sum(max(0, n-3) for n in t['per_request'].values())
        if t['borrowed']: borrowed_events.append(t)
    assert len(borrowed_events) == b['executed_borrowing_passes']
    assert sum(t['borrowed'] for t in borrowed_events) == b['executed_borrowed_cells']
    for rid, counts in f['ambiguity_feedback'].items():
        events = f['ambiguity_events'][rid]
        assert counts['reads'] == counts['stale'] + counts['agreements'] + counts['disagreements']
        assert counts['disagreements'] == len(events)
        assert counts['offered'] == sum(e['offered'] for e in events)
        for e in events:
            assert e['parent'][0] == e['child'][0] == rid and e['checkpoint'] in (2, 3)
            assert e['old_token'] != e['new_token'] and isfinite(e['gap']) and e['gap'] >= 0
            assert 0 <= e['child_loops_at_plan'] < e['checkpoint']
            assert 1 <= e['child_loops_at_readout'] <= e['child_loops_at_plan'] + 1
            assert e['offered'] == (e['gap'] < margin)
            assert e['weight'] == (min(exp(-e['gap']), nextafter(1.0, 0.0)) if e['offered'] else 0)
            assert e['target_token'] is not None or e['parent_discarded_before_target']
            assert not (e['target_token'] is not None and e['parent_discarded_before_target'])
            if e['offered']:
                assert type(e['survived_next_prepare']) is bool and type(e['child_became_verified_root']) is bool
                assert e['prepare_observation'] in ('next_prepare', 'terminated_before_next_prepare')
                if e['prepare_observation'] == 'terminated_before_next_prepare':
                    assert not e['survived_next_prepare'] and not e['child_became_verified_root']
                if e['child_became_verified_root']:
                    assert e['survived_next_prepare'] and e['target_token'] == e['old_token']


def main():
    launch = read_json(HERE/'launch.json'); status = read_json(HERE/'status.json')
    proof = read_json(HERE/'terminal-backup.json')
    assert status['stage'] == 'complete' and status['returncode'] == 0
    assert len(status['queue']['terminal']) == 2
    assert proof['readback_verified'] and proof['sha256'] == proof['readback_sha256']
    rows, comparisons = [], []
    for task, batch in enumerate((32, 64)):
        path = HERE/'receipts'/f'{task:03d}.json.gz'
        p = read_json(path); verified = audit(path)
        assert p['code_commit'] == launch['source_commit'] and p['gpu_uuid'] == launch['gpu_uuid']
        assert p['inputs_sha256'] == launch['inputs_sha256'] and p['model'] == 'ouro-1.4b'
        assert p['batch'] == batch and p['tokens'] == 128
        assert p['order'] == ['ar', 'loopcache1', UNIT, ZERO, LOCAL, GLOBAL]
        timing = {name: a['timing'] for name, a in p['arms'].items()}
        for name, margin, allocation in ((ZERO, 0, 'global'), (LOCAL, .125, 'independent'), (GLOBAL, .125, 'global')):
            check_ambiguity(timing[name]['forest'], timing[name], batch, margin, allocation)
        u, z = timing[UNIT], timing[ZERO]
        for key in ('recurrent_forwards', 'loop_rows', 'loop_steps', 'decoded_tokens'):
            assert u[key] == z[key], key
        for key in ('work', 'generation', 'suffix', 'readout_gates'):
            assert digest(u['forest'][key]) == digest(z['forest'][key]), key
        for row in verified:
            name = row['arm']; t = timing[name]; f = t.get('forest', {}); b = f.get('ambiguity_budget', {})
            events = [e for es in f.get('ambiguity_events', {}).values() for e in es if e['offered']]
            rows.append(dict(batch=batch, method=name, tokens_per_second=row['tokens_per_second'],
                speedup_vs_ar=row['speedup'], relative_to_m1=row['tokens_per_second']/p['arms']['loopcache1']['tokens_per_second'],
                core_forwards=t['recurrent_forwards'], actual_rows=t['loop_rows'], gamma=t['gamma'],
                offered=len(events), survived=sum(bool(e['survived_next_prepare']) for e in events),
                actual_borrowing_passes=b.get('executed_borrowing_passes', 0),
                actual_borrowed_cells=b.get('executed_borrowed_cells', 0),
                actual_optional_cells=b.get('executed_optional_cells', 0), exact=True))
        rates = {name: a['tokens_per_second'] for name, a in p['arms'].items()}
        b = timing[GLOBAL]['forest']['ambiguity_budget']
        comparisons.append(dict(batch=batch, zero_gate_observed_work_matches_unit=True,
            global_vs_local=rates[GLOBAL]/rates[LOCAL], global_vs_unit=rates[GLOBAL]/rates[UNIT],
            global_vs_m1=rates[GLOBAL]/rates['loopcache1'], zero_gate_vs_unit=rates[ZERO]/rates[UNIT],
            global_saved_core_vs_unit=u['recurrent_forwards']-timing[GLOBAL]['recurrent_forwards'],
            global_extra_rows_vs_unit=timing[GLOBAL]['loop_rows']-u['loop_rows'],
            actual_borrowing_passes=b['executed_borrowing_passes'],actual_borrowed_cells=b['executed_borrowed_cells']))
    assert len(rows) == 12
    result = dict(role='development_only_not_mixed64', formal_groups=0, timed_arms=12, all_exact=True,
                  goal_complete=False, source_commit=launch['source_commit'], comparisons=comparisons)
    (HERE/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    with (HERE/'metrics.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    for name, label in LABELS.items():
        data = [r for r in rows if r['method'] == name]
        for ax, key in zip(axes, ('tokens_per_second', 'core_forwards', 'actual_rows')):
            ax.plot([r['batch'] for r in data], [r[key] for r in data], marker='o', label=label)
    for ax, title in zip(axes, ('Output tokens / second', 'Serial core forwards', 'Actually computed rows')):
        ax.set_title(title); ax.set_xlabel('Batch size'); ax.set_xticks([32, 64]); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7); fig.suptitle('Spare-budget ambiguity — actual borrowed computation, development only')
    fig.savefig(HERE/'performance.png', dpi=150); plt.close(fig)
    table = ''.join(f'<tr><td>{r["batch"]}</td><td>{LABELS[r["method"]]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["actual_borrowing_passes"]}</td><td>{r["actual_borrowed_cells"]}</td></tr>' for r in rows)
    findings = ''.join(f'<li>B{c["batch"]}：global/local={c["global_vs_local"]:.4f}，global/unit={c["global_vs_unit"]:.4f}，global/M1={c["global_vs_m1"]:.4f}；真实借用{c["actual_borrowing_passes"]}次、{c["actual_borrowed_cells"]}个loop cell；相对unit少{c["global_saved_core_vs_unit"]}次core、多{c["global_extra_rows_vs_unit"]}行。</li>' for c in comparisons)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>共享空余预算中的歧义</title><style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}.note{background:#eef4fb;padding:16px}</style><h1>主路径保底，歧义支路竞争空余预算</h1><p>两档12计时臂全部匹配共同完整SGLang AR。128输出、warmup4排除、同卡同arena、统一空闲槽位，每臂一次。零margin控制与unit实际工作、生成和提交/丢弃工作量一致，单独呈现额外比较与记账成本。</p><p class="note">此处exp(-gap)是原始logit差值的排序代理，不是概率。保留许可、下一prepare存活、真正进入advance的借用loop cell分别记录；主路径和根始终保留，候选总预算3A。EOS在下次prepare前结束单独标记。开发输入此前已观测，不是正式64次或盲测，单次计时没有方差估计，不作SOTA声明。</p><ul>''' + findings + '''</ul><img src="performance.png" alt="batch变化下吞吐与实际工作"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>core</th><th>实际行</th><th>真实借用pass</th><th>真实借用cell</th></tr>''' + table + '''</table><p>完整target始终决定提交，KV不移动到不同父前缀。只有实际发生共享、减少等待且付清额外计算后超过强对照，才考虑正式扩展；设置global本身不构成收益证据。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">事件与真实计算审计</a> · <a href="terminal-backup.json">服务器备份GET回读</a> · <a href="README.md">机制与CPU证明</a> · <a href="../index.html">全部报告</a></p></html>''')
    print(json.dumps(result))


if __name__ == '__main__': main()
