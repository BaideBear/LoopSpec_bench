"""Verify terminal cells against the original frozen inputs; report partial coverage."""
import csv
import json
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import subprocess
from bench.recurrent.forest import ForestConfig
from scripts.plan_forest_mixed64 import arm_specs
from scripts.audit_forest_probe import audit_allocator_placement
import tarfile
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import ROOT, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.forest_costs import comparison_inputs,bind_costs
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA

HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
FROZEN = ROOT / 'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
METHODS = [*BASELINES, 'forest']
CANDIDATE_ALIAS = 'load_joint16_quiet_metadata'
CANDIDATE_PROSE = '固定R8/R16/R24全局N3'
CHECK_REMAINING_QUEUE = True
WORKLOAD = 'historical'
DRAFT = 8
VERIFY_COSTS = False
QUEUE_BATCH_ORDER = (32,16,8,4,2,1)
QUEUE_GROUP_FIELD = 'combined_panel_groups'
DEPENDENCY_BATCH = 64
DEPENDENCY_FILE = 'dependency-receipt.json'


def main():
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    matrix = read_json(CONFIG)
    rows, coverage, per_group = [], [], []
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        assets = Path(temporary)
        canonical = assets / matrix['canonical']['path']
        canonical.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ARCHIVE) as tar:
            manifest = json.load(tar.extractfile('manifest.json'))
            item, = [m for m in manifest['files'] if m['sha256'] == matrix['canonical']['sha256']]
            canonical.write_bytes(tar.extractfile(item['path']).read())
            cohort=None
            if WORKLOAD=='independent':
                item,=[m for m in manifest['files'] if m['sha256']==matrix['independent_cohort_sha256']]
                cohort=assets/'cohort.json';cohort.write_bytes(tar.extractfile(item['path']).read())
        for batch in (1, 2, 4, 8, 16, 32, 64):
            path = HERE / f'b{batch}.json.gz'
            if not path.exists():
                coverage.append(dict(batch=batch, status='not_collected', groups=0))
                continue
            packet = unseal(path)
            binding = unseal(HERE / f'b{batch}-binding.json')
            assert all(digest(packet[k]) == digest(v) for k, v in binding.items())
            cell = packet['cell']
            assert (cell['model'], cell['draft'], cell['workload'], cell['batch']) == ('huginn-3.5b', DRAFT, WORKLOAD, batch)
            assert cell['share_prompt_kv']==(WORKLOAD=='historical')
            assert packet['original_frozen_sha256'] == ORIGINAL_FROZEN_SHA
            assert packet['canonical_free_slots']
            actual=deepcopy(cell['arms'])
            actual['forest']['config']=asdict(ForestConfig(**actual['forest']['config']))
            assert digest(actual)==digest(arm_specs('huginn-3.5b',DRAFT,CANDIDATE_ALIAS))
            for name,checksum in packet['sources'].items():
                assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{packet["code_commit"]}:{name}'])).hexdigest()==checksum
            assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{packet["code_commit"]}:scripts/run_forest_mixed64.py'])).hexdigest()==packet['runner_sha256']
            for row in packet['cases']:
                audit_allocator_placement(dict(canonical_free_slots=True,arms={k:dict(allocator_placement=v['allocator_placement']) for k,v in row['arms'].items()}))
                for name,spec in cell['arms'].items():
                    t=row['arms'][name]
                    if spec['quiet_window']>1:assert t['quiet_scheduling']['window']==spec['quiet_window']
                    if spec['atomic_cycles']:assert t['atomic_cycles']['scheduler_steps']<t['recurrent_forwards']
            records, cases = paired64.load_cases(matrix, assets, cohort, 'huginn-3.5b', WORKLOAD, batch)
            slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix, 'huginn-3.5b', WORKLOAD, batch, records, cases)
            assert digest(cell['samples'])==digest(slots) and cell['slots_sha256']==digest(slots)
            assert cell['input_sha256']==[[digest(records[k][0]) for k in case] for case in slots]
            if VERIFY_COSTS:
                source_cell = None
                if packet['packloop_costs'].get('borrowed_ragged_geometry') is not None:
                    assert batch == 32 and WORKLOAD == 'historical'
                    original_records, original_cases = paired64.load_cases(
                        matrix, assets, None, 'huginn-3.5b', 'historical', 64)
                    original_slots = paired64.frozen_slots((FROZEN, ORIGINAL_FROZEN_SHA), matrix,
                        'huginn-3.5b', 'historical', 64, original_records, original_cases)
                    source_cell = dict(cell, batch=64, samples=original_slots)
                values,provenance=comparison_inputs(ARCHIVE,cell,source_cell=source_cell)
                _,transfer=bind_costs(values,packet['packloop_costs']['actual_identity'],cell,records,128,matrix,plan_sha=ORIGINAL_FROZEN_SHA)
                assert digest(dict(provenance,**transfer))==digest(packet['packloop_costs'])
            summary = paired64.summarize(packet['cases'], slots, records, 128, METHODS,
                                         share_prompt_kv=cell['share_prompt_kv'], require_witnesses=True)
            assert digest(summary) == digest(packet['summary'])
            exact = all(v['matched_cases'] == len(slots) for v in summary['methods'].values())
            assert packet['status'] == ('ok' if exact else 'mismatch')
            terminal = read_json(HERE / f'b{batch}-terminal.json')
            assert terminal['failure'] is None and terminal['returncode'] == (0 if exact else 1)
            backup = read_json(HERE / f'b{batch}-backup.json')
            assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
            best = max(BASELINES, key=lambda m: summary['methods'][m]['timing']['tokens_per_second'])
            best_rate = summary['methods'][best]['timing']['tokens_per_second']
            ar = summary['shared_ar']['tokens_per_second']
            coverage.append(dict(batch=batch, status=packet['status'], groups=len(slots), source_sha256=sha256_file(path),
                                 interrupted_attempts=len(packet['interrupted_attempts']), strongest_baseline=best,
                                 code_commit=packet['code_commit'],gpu_uuid=packet['gpu_uuid'],
                                 packloop_cost_differences=packet['packloop_costs']['differing_fields'],
                                 packloop_costs_approximate=packet['packloop_costs']['scheduling_costs_approximate'],
                                 borrowed_ragged_geometry=packet['packloop_costs'].get('borrowed_ragged_geometry'),
                                 ragged_costs=packet['packloop_costs'].get('ragged_costs')))
            for name in ('ar', *METHODS):
                arms = [r['arms'][name] for r in packet['cases']]
                tokens = sum(a['output_tokens'] for a in arms)
                seconds = sum(a['batch_seconds'] for a in arms)
                rate = tokens / seconds
                matched = name == 'ar' or summary['methods'][name]['matched_cases'] == len(slots)
                rows.append(dict(batch=batch, method=name, groups=len(slots), output_tokens=tokens,
                    seconds=seconds, tokens_per_second=rate, speedup_vs_ar=rate/ar if matched else None,
                    relative_to_strongest_baseline=rate/best_rate if matched else None, strongest_baseline=best,
                    core_forwards=sum(a['recurrent_forwards'] for a in arms),
                    actual_loop_rows=sum(a['loop_rows'] for a in arms),
                    gamma=cell['target_depth']*sum(a['decoded_tokens'] for a in arms)/sum(a['loop_steps'] for a in arms),
                    actual_rows_per_decoded_token=sum(a['loop_rows'] for a in arms)/sum(a['decoded_tokens'] for a in arms),
                    exact=matched))
            for r in packet['cases']:
                rates = {m: a['output_tokens']/a['batch_seconds'] for m, a in r['arms'].items()}
                per_group.append(dict(batch=batch, slot=r['slot'], samples=r['samples'], rates=rates))
    assert rows
    with (HERE / 'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    completed = sum(c['groups'] for c in coverage)
    audit = dict(status='verified_terminal_cells', planned_groups=64, completed_groups=completed,
        completed_cells=sum(c['groups'] > 0 for c in coverage), planned_cells=7, coverage=coverage,
        original_frozen_sha256=ORIGINAL_FROZEN_SHA, goal_complete=False,candidate=CANDIDATE_ALIAS,
        draft=DRAFT,cost_dependencies_revalidated=VERIFY_COSTS,
        scope=f'Huginn-3.5B d{DRAFT} {WORKLOAD} only; other drafts/workloads not covered; PackLoop costs transferred')
    candidates = [r for r in rows if r['method'] == 'forest']
    audit.update(panel_complete=completed==64 and len(candidates)==7,
        shared_ar_executions=completed, total_timed_arm_executions=completed*11,
        candidate_clears_measured_baselines_in_tiers=sum(
            r['exact'] and r['relative_to_strongest_baseline'] is not None
            and r['relative_to_strongest_baseline'] >= 1 for r in candidates),
        candidate_tiers_evaluated=len(candidates))
    if audit['panel_complete'] and CHECK_REMAINING_QUEUE:
        terminal = read_json(HERE/'terminal-matrix.json')
        assert terminal['stage']=='complete'
        assert tuple(r['batch'] for r in terminal['terminal'])==QUEUE_BATCH_ORDER
        assert terminal[QUEUE_GROUP_FIELD]==64
        if DEPENDENCY_BATCH is not None:
            dependency=read_json(HERE/DEPENDENCY_FILE)
            assert dependency['completed_groups']==9 and dependency['sha256']==sha256_file(HERE/f'b{DEPENDENCY_BATCH}.json.gz')
        else:
            assert terminal['accepted_groups']==64
        assert all(r['returncode']==0 and r['complete'] for r in terminal['terminal'])
        backup = read_json(HERE/'full-backup.json')
        assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
        audit['complete_queue_and_backup_verified'] = True
    elif audit['panel_complete']:
        audit['complete_cell_backups_verified'] = True
    (HERE / 'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    (HERE / 'per-group.json').write_text(json.dumps(per_group, indent=2)+'\n')
    batches = sorted({r['batch'] for r in rows})
    assert all(r['exact'] for r in rows), 'Preserve mismatches in audit/CSV; do not plot unqualified speedups'
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    if len(batches) == 1:
        for ax, field, title in zip(axes, ('tokens_per_second', 'speedup_vs_ar'), ('Output tokens / second', 'Speedup versus shared SGLang AR')):
            data = sorted(rows, key=lambda r: r[field])
            ax.barh([r['method'] for r in data], [r[field] for r in data],
                    color=['#cf6a32' if r['method']=='forest' else '#407db0' for r in data])
            ax.set_title(title)
            ax.grid(axis='x', alpha=.2)
    else:
        for ax, field, title in zip(axes, ('tokens_per_second', 'relative_to_strongest_baseline'), ('Output tokens / second', 'Relative to strongest baseline in each tier')):
            for name in METHODS:
                data = sorted([r for r in rows if r['method']==name], key=lambda r:r['batch'])
                ax.plot([r['batch'] for r in data], [r[field] for r in data], 'o-', label=name)
            ax.set_xscale('log', base=2); ax.set_xticks(batches, [str(b) for b in batches]); ax.set_xlabel('Batch size')
            ax.set_title(title); ax.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        axes[1].axhline(1, color='black', ls='--')
    fig.suptitle(f'Frozen Huginn-3.5B d{DRAFT} {WORKLOAD}: {completed}/64 batch groups collected')
    fig.savefig(HERE/'performance.png', dpi=140); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5.5),layout='constrained')
    for ax,field,title in zip(axes,('core_forwards','gamma','actual_rows_per_decoded_token'),
            ('Actual core forwards','Gamma: T x decoded tokens / serial steps','Actual rows / decoded token')):
        if len(batches)==1:
            data=[r for r in rows if r['batch']==batches[0]]
            ax.barh([r['method'] for r in data],[r[field] for r in data],
                    color=['#cf6a32' if r['method']=='forest' else '#407db0' for r in data]);ax.grid(axis='x',alpha=.2)
        else:
            for name in METHODS:
                data=sorted([r for r in rows if r['method']==name],key=lambda r:r['batch'])
                ax.plot([r['batch'] for r in data],[r[field] for r in data],'o-',label=name)
            ax.set_xscale('log',base=2);ax.set_xticks(batches,[str(b) for b in batches]);ax.set_xlabel('Batch size');ax.grid(alpha=.2)
        ax.set_title(title,fontsize=10)
    if len(batches)>1:axes[0].legend(fontsize=7)
    fig.suptitle('Measured work: gamma is not throughput; unmeasured tiers omitted')
    fig.savefig(HERE/'work.png',dpi=150);plt.close(fig)
    table = ''.join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.2f}</td><td>{r["speedup_vs_ar"]:.3f}</td><td>{r["relative_to_strongest_baseline"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_loop_rows"]}</td></tr>' for r in rows)
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Forest正式64组对照</title><style>body{font:16px system-ui;max-width:1250px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style><h1>Huginn-3.5B / d8 / historical：正式冻结对照</h1>'''+f'<p>已采集并审计{completed}/64批、{audit["completed_cells"]}/7档的终态结果。未完成档位不填零。每组各臂计时一次，共享一个AR，顺序交替，所有成功输出均按原冻结输入和输出hash核验。</p>'+'''<p>候选为固定R8/R16/R24全局N3。九个方法与Forest使用同一物理arena，AR/WFD/LoopFill/Forest启用适用的metadata quiet；LoopSpec/双草稿/CopyLoop启用原子阶段执行。实际吞吐使用新卡同模型、同arena配对测量。PackLoop沿用原档位成本，跨卡UUID差异明确披露；该近似对照不能代替重新调优后的最优调度保证。B64成本表含493个shape估计点；后续B32显式借用同组B64活跃数表，缺失原成本SHA保持记录。本面板已观察，后续改参应标记探索并使用独立面板确认。B64 slot=6部分阶段与GPU7短开发实验并行；单次结果不提供方差或稳定优势保证。</p><img src="performance.png" alt="已完成档位的吞吐与加速"><img src="work.png" alt="实际core、gamma与计算行"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对AR</th><th>相对最强基线</th><th>core总数</th><th>实际行</th></tr>'''+table+'''</table><p><a href="audit.json">审计与缺项</a> · <a href="metrics.csv">CSV</a> · <a href="per-group.json">逐组结果</a> · <a href="README.md">解释与限制</a> · <a href="../index.html">所有报告</a></p><p>γ按目标深度×prefill后输出token数÷请求串行loop steps总数计算；实际行包含未提交的推测计算。两者用于解释工作量，不代替端到端吞吐。其他草稿与独立面板尚未由本报告覆盖，不能宣称整体SOTA。</p></html>'''
    html=html.replace('候选为固定R8/R16/R24全局N3。','候选为'+CANDIDATE_PROSE+'。')
    (HERE/'report.html').write_text(html.replace('d8 / historical',f'd{DRAFT} / '+WORKLOAD))
    print(json.dumps(audit))


if __name__ == '__main__': main()
