"""Reopen the frozen middle-tier controls; never splice endpoint probe speeds."""
import csv
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bench.common import ROOT, digest, read_json
from bench.recurrent import paired64
from bench.recurrent.forest_costs import comparison_inputs, bind_costs
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_forest_probe import audit_allocator_placement
from scripts.plan_forest_mixed64 import BASELINES, ORIGINAL_FROZEN_SHA, cell_geometry
from scripts.run_ouro_mid_controls import profiles_for

HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
FROZEN = ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
ORIGINAL = HERE.parent/'20261204-frozen64-ouro14-d1-historical'
ORDER = ['ar',*BASELINES,'forest_unit','forest_wide16q4','linear_split']


def main():
    available = [b for b in (4,8,16,32) if (HERE/f'b{b}.json.gz').exists()]
    if not available:
        print('No Ouro middle-tier terminal receipts collected; no performance or SOTA claimed')
        return
    assert sha256_file(FROZEN) == ORIGINAL_FROZEN_SHA
    launch = read_json(HERE/'launch.json')
    assert launch['code_commit'] == 'ace6aa7adc70d962a0fd15afbf0b2955237d236f'
    matrix = read_json(CONFIG)
    rows, coverage, work_controls = [], [], []
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        assets = Path(temporary)
        with tarfile.open(ARCHIVE) as tar:
            manifest = json.load(tar.extractfile('manifest.json'))
            entry, = [r for r in manifest['files'] if r['sha256'] == matrix['canonical']['sha256']]
            raw = tar.extractfile(entry['path']).read()
            assert sha256(raw).hexdigest() == entry['sha256']
            path = assets/matrix['canonical']['path'];path.parent.mkdir(parents=True);path.write_bytes(raw)
        for batch in available:
            packet = unseal(HERE/f'b{batch}.json.gz')
            binding = unseal(HERE/f'b{batch}-binding.json')
            assert all(digest(packet[k]) == digest(v) for k,v in binding.items())
            assert packet['code_commit'] == launch['code_commit']
            assert packet['gpu_uuid'] == launch['gpu_uuid'] == 'GPU-8b283d72-0185-bffe-2f96-79fe5a3bbf5d'
            assert packet['original_frozen_sha256'] == ORIGINAL_FROZEN_SHA
            assert packet['candidate_plan_sha256'] == launch['candidate_plan_sha256']
            assert (packet['model'],packet['draft'],packet['workload'],packet['batch'],packet['tokens'],packet['context'],packet['seed']) == (
                'ouro-1.4b',1,'historical',batch,128,2048,20261125)
            assert packet['formal_groups'] == packet['original_slot'] == 0
            assert packet['timed_executions_per_successful_arm'] == 1 and packet['canonical_free_slots']
            assert packet['share_prompt_kv'] is False and not packet['interrupted_attempts']
            original = unseal(ORIGINAL/f'b{batch}.json.gz')['cell']
            records,cases = paired64.load_cases(matrix,assets,None,'ouro-1.4b','historical',batch)
            slots = paired64.frozen_slots((FROZEN,ORIGINAL_FROZEN_SHA),matrix,'ouro-1.4b','historical',batch,records,cases)
            assert digest(slots) == original['slots_sha256']
            assert packet['samples'] == list(slots[0])
            assert packet['input_sha256'] == [digest(records[k][0]) for k in slots[0]]
            profiles = profiles_for(original)
            assert list(packet['profiles']) == ORDER and digest(profiles) == digest(packet['profiles'])
            geometry_specs = deepcopy(original['arms']);geometry_specs['forest'] = profiles['forest_wide16q4']
            cell = dict(original,arena=cell_geometry('ouro-1.4b',1,batch,slots,records,128,False,geometry_specs))
            assert digest(packet['arena']) == digest(cell['arena'])
            assert digest(packet['original_arena']) == digest(original['arena'])
            values,provenance = comparison_inputs(ARCHIVE,cell)
            _,transfer = bind_costs(values,packet['packloop_costs']['actual_identity'],cell,records,128,matrix,plan_sha=ORIGINAL_FROZEN_SHA)
            assert digest(dict(provenance,**transfer)) == digest(packet['packloop_costs'])
            for name,checksum in packet['sources'].items():
                assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',packet['code_commit']+':'+name])).hexdigest() == checksum
            runner = subprocess.check_output(['git','-C',str(ROOT),'show',packet['code_commit']+':scripts/run_ouro_mid_controls.py'])
            assert sha256(runner).hexdigest() == packet['runner_sha256']
            summary = paired64.summarize(packet['cases'],[slots[0]],records,128,ORDER[1:],share_prompt_kv=False,require_witnesses=True)
            assert digest(summary) == digest(packet['summary'])
            exact = all(m['matched_cases'] == 1 for m in summary['methods'].values())
            assert packet['status'] == ('ok' if exact else 'mismatch')
            for case in packet['cases']:
                audit_allocator_placement(dict(canonical_free_slots=True,arms={k:dict(allocator_placement=v['allocator_placement']) for k,v in case['arms'].items()}))
            terminal = read_json(HERE/f'b{batch}-terminal.json')
            assert terminal['complete'] and terminal['returncode'] == (0 if exact else 1) and terminal['failure'] is None
            assert terminal['result_sha256'] == sha256_file(HERE/f'b{batch}.json.gz')
            backup = read_json(HERE/f'b{batch}-backup.json')
            assert backup['readback_verified'] and backup['sha256'] == backup['readback_sha256']
            arms = packet['cases'][0]['arms']
            best = max(('ar',*BASELINES),key=lambda m:arms[m]['output_tokens']/arms[m]['batch_seconds'])
            best_rate = arms[best]['output_tokens']/arms[best]['batch_seconds']
            ar_rate = arms['ar']['output_tokens']/arms['ar']['batch_seconds']
            for name in ORDER:
                t = arms[name];rate = t['output_tokens']/t['batch_seconds']
                matched = name=='ar' or summary['methods'][name]['matched_cases']==1
                rows.append(dict(batch=batch,method=name,tokens_per_second=rate,
                    speedup_vs_ar=rate/ar_rate if matched else None,
                    relative_to_strongest_reference=rate/best_rate if matched else None,strongest_reference=best,
                    core_forwards=t['recurrent_forwards'],actual_loop_rows=t['loop_rows'],
                    gamma=4*t['decoded_tokens']/t['loop_steps'],actual_rows_per_decoded_token=t['loop_rows']/t['decoded_tokens'],exact=matched))
            keys = ('recurrent_forwards','loop_rows','loop_steps','decoded_tokens')
            work_controls.append(dict(batch=batch,linear_work_matches_unit=all(arms['linear_split'][k]==arms['forest_unit'][k] for k in keys)))
            coverage.append(dict(batch=batch,status=packet['status'],source_sha256=sha256_file(HERE/f'b{batch}.json.gz'),
                packloop_approximation=packet['packloop_costs']['differing_fields'],shared_ar_executions=1,timed_arms=13))
    audit = dict(role='observed_original_slot_development_controls',formal_groups=0,goal_complete=False,
        planned_groups=4,completed_groups=len(available),timed_arms=len(rows),coverage=coverage,work_controls=work_controls,
        missing_batches=[b for b in (4,8,16,32) if b not in available],
        scope='One original slot per middle tier; endpoint speeds and full64 performance are not combined')
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    with (HERE/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    assert all(r['exact'] for r in rows), 'Preserve mismatch audit; do not plot unqualified speedups'
    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for name in ORDER:
        data=[r for r in rows if r['method']==name]
        for ax,field in zip(axes,('tokens_per_second','relative_to_strongest_reference','actual_rows_per_decoded_token')):
            ax.plot([r['batch'] for r in data],[r[field] for r in data],'o-',label=name)
    for ax,title in zip(axes,('Output tokens / second','Relative to strongest baseline or AR','Actual loop rows / decoded token')):
        ax.set_xscale('log',base=2);ax.set_xticks(available,[str(b) for b in available]);ax.set_xlabel('Batch size');ax.set_title(title,fontsize=10);ax.grid(alpha=.2)
    axes[0].legend(fontsize=6);axes[1].axhline(1,color='black',ls='--')
    fig.suptitle('Ouro-1.4B d1: observed slot0 middle-tier controls, not full64')
    fig.savefig(HERE/'performance.png',dpi=140);plt.close(fig)
    table=''.join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.2f}</td><td>{r["relative_to_strongest_reference"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_loop_rows"]}</td></tr>' for r in rows)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ouro中间档完整对照</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}</style><h1>Ouro中间档：窄链、线性执行与宽树</h1><p>仅原固定输入slot0的开发筛选，每档共同AR、九个baseline和三个候选各计时一次。128输出、warmup4排除，同GPU6同arena。未完成档不填零；既有B1/B64开发速度不拼入本曲线，不作正式64次或SOTA结论。</p><p>PackLoop使用原EOQ、原成本与原width文件，跨卡差异在审计披露。原始token、请求顺序、配置、实际arena、代码SHA、计算量及同AR输出重新核验。线性与unit工作量是否相同另行记录；即使总计数相同，也不证明逐pass GPU前缀或纯主机开销归因。</p><img src="performance.png" alt="中间batch吞吐、相对强参考及实际行"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对最强参考</th><th>core</th><th>实际行</th></tr>'''+table+'''</table><p><a href="audit.json">审计及缺项</a> · <a href="metrics.csv">CSV</a> · <a href="README.md">计划与边界</a> · <a href="../index.html">所有报告</a></p></html>''')
    print(json.dumps(audit))


if __name__=='__main__': main()
