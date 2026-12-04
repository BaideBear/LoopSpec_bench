"""Keep argmax tie handling separate from the cost of normalized scores."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json, digest
from scripts.audit_forest_probe import audit

HERE = Path(__file__).resolve().parent
TOP2, ARGMAX, UNIT = ('ouro_readout_' + s for s in ('top2', 'argmax', 'unit'))
LABELS = {'ar': 'SGLang AR', 'loopcache1': 'LoopCache M1', TOP2: 'Normalized / Top2 proposal',
          ARGMAX: 'Normalized / argmax proposal', UNIT: 'Unit marker / argmax proposal'}


def main():
    launch = read_json(HERE / 'launch.json'); status = read_json(HERE / 'status.json')
    proof = read_json(HERE / 'terminal-backup.json')
    assert status['stage'] == 'complete' and status['returncode'] == 0
    assert len(status['queue']['terminal']) == 2
    assert proof['readback_verified'] and proof['sha256'] == proof['readback_sha256']
    rows, comparisons = [], []
    for task, batch in enumerate((32, 64)):
        path = HERE / 'receipts' / f'{task:03d}.json.gz'
        p = read_json(path); verified = audit(path)
        assert p['code_commit'] == launch['source_commit'] and p['gpu_uuid'] == launch['gpu_uuid']
        assert p['inputs_sha256'] == launch['inputs_sha256'] and p['model'] == 'ouro-1.4b'
        assert p['batch'] == batch and p['tokens'] == 128
        assert p['order'] == ['ar', 'loopcache1', TOP2, ARGMAX, UNIT]
        timing = {name: arm['timing'] for name, arm in p['arms'].items()}
        normal, unit = timing[ARGMAX], timing[UNIT]
        nf, uf = normal['forest'], unit['forest']
        assert nf['draft_score_kind'] == 'normalized_probability_argmax_winner'
        assert uf['draft_score_kind'] == 'unit_structural_marker'
        expected = dict(nf['config'], unit_winner_scores=True)
        assert digest(expected) == digest(uf['config'])
        assert nf['candidate_options'] == uf['candidate_options'] and uf['candidate_options']['suffix_budget'] == 0
        for f in (nf, uf):
            assert f['config']['argmax_winner'] and f['config']['prune_nodes'] == 3
            assert f['config']['min_confidence'] == 1e-300
            assert f['pruning']['max_request_candidates'] <= 3
        for key in ('recurrent_forwards', 'loop_rows', 'loop_steps', 'decoded_tokens'):
            assert normal[key] == unit[key], key
        for key in ('work', 'generation', 'suffix', 'readout_gates'):
            assert digest(nf[key]) == digest(uf[key]), key
        # Probability cutoffs differ by design. Compare observed selected counts,
        # not a fictitious equality of probabilities and unit markers.
        for key in ('proposed_node_steps', 'kept_node_steps', 'discarded_nodes', 'discarded_computed_nodes'):
            assert nf['pruning'][key] == uf['pruning'][key], key
        trace = lambda f: [{k: e[k] for k in ('step', 'budget', 'kept', 'per_request')}
                           for e in f['pruning']['trace']]
        assert digest(trace(nf)) == digest(trace(uf))
        for row in verified:
            name = row['arm']; t = timing[name]
            rows.append(dict(batch=batch, method=name, tokens_per_second=row['tokens_per_second'],
                speedup_vs_ar=row['speedup'], relative_to_m1=row['tokens_per_second'] / p['arms']['loopcache1']['tokens_per_second'],
                core_forwards=t['recurrent_forwards'], actual_rows=t['loop_rows'],
                gamma=t['gamma'], exact=True))
        rates = {name: arm['tokens_per_second'] for name, arm in p['arms'].items()}
        comparisons.append(dict(batch=batch, observed_model_work_matches=True,
            unit_vs_normalized_argmax=rates[UNIT] / rates[ARGMAX],
            unit_vs_m1=rates[UNIT] / rates['loopcache1'], argmax_vs_top2=rates[ARGMAX] / rates[TOP2],
            max_candidates=uf['pruning']['max_request_candidates']))
    assert len(rows) == 10
    report = dict(role='development_only_not_mixed64', formal_groups=0, timed_arms=10, all_exact=True,
                  goal_complete=False, source_commit=launch['source_commit'], comparisons=comparisons,
                  screen_beats_m1_in_both_tiers=all(c['unit_vs_m1'] > 1 for c in comparisons))
    (HERE / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    with (HERE / 'metrics.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    for name, label in LABELS.items():
        data = [r for r in rows if r['method'] == name]
        for ax, key in zip(axes, ('tokens_per_second', 'core_forwards', 'actual_rows')):
            ax.plot([r['batch'] for r in data], [r[key] for r in data], marker='o', label=label)
    for ax, title in zip(axes, ('Output tokens / second', 'Serial core forwards', 'Actually computed rows')):
        ax.set_title(title); ax.set_xticks([32, 64]); ax.set_xlabel('Batch size'); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); fig.suptitle('Unary readout cost — matched argmax controls, development only')
    fig.savefig(HERE / 'performance.png', dpi=150); plt.close(fig)
    table = ''.join(f'<tr><td>{r["batch"]}</td><td>{LABELS[r["method"]]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td></tr>' for r in rows)
    findings = ''.join(f'<li>B{c["batch"]}：unit/归一化argmax={c["unit_vs_normalized_argmax"]:.4f}，unit/M1={c["unit_vs_m1"]:.4f}；实际行、core forward和逐请求工作相同，最多{c["max_candidates"]}个候选。</li>' for c in comparisons)
    (HERE / 'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单路径读出成本</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.note{background:#eef4fb;padding:16px}</style><h1>单路径读出：先固定argmax，再省归一化Top2</h1><p>两个batch各一次、10计时臂全部匹配同卡完整SGLang AR；128输出、warmup4排除、共同arena和统一空闲槽位。CPU核对逐Lane和KV提交/丢弃；GPU收据核对实际行、forward、逐请求工作、生成与保留数量一致。</p><p class="note">单位权重明确是结构标记，不是概率。此控制仅限T4/R1/R2/R3、无后缀、互斥单路径与N3完整流水线；不能拿它替代宽树中真正参与跨请求竞争的概率。原Top2在并列时的首元素可能不同于argmax，故单列Top2提案控制，性能归因只比较相同argmax的两个控制。每臂单次，没有重复方差；这是已观测开发输入，不是正式64次或盲测，不作SOTA声明。</p><ul>''' + findings + '''</ul><img src="performance.png" alt="读出控制随批大小变化的吞吐与实际工作"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>core</th><th>实际行</th></tr>''' + table + '''</table><p>此结果隔离的是省去softmax/Top2和相应打包后整条路径的净差，不是单一kernel的耗时。模型core、target和基线kernel保持同一实现。正的1e-300底线只删除零边，避免把较小但正的路径乘积误剪；每请求最大三个候选的约束在收据中再次核验。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="terminal-backup.json">服务器备份回读</a> · <a href="README.md">受限条件与CPU证明</a> · <a href="../index.html">全部报告</a></p></html>''')
    print(json.dumps(report))


if __name__ == '__main__': main()
