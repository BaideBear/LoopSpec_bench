"""Audit the observed-slot width factor against frozen inputs and real tokens."""
import csv,json,subprocess,tarfile,tempfile
from hashlib import sha256
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import ROOT,digest,read_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import unseal,validate_arm
from bench.recurrent.matrix import CONFIG,sha256_file
from scripts.audit_forest_probe import audit_allocator_placement
from scripts.run_huginn_suffix_factor import validate_reference,factor_profiles

HERE=Path(__file__).resolve().parent


def main():
    proof=read_json(HERE/'terminal-backup.json');archive=HERE/'terminal-evidence.tar.gz'
    assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']==sha256_file(archive)
    assert proof['bytes']==archive.stat().st_size
    with tempfile.TemporaryDirectory() as tmp:
        assets=Path(tmp);matrix=read_json(CONFIG);canonical=assets/matrix['canonical']['path'];canonical.parent.mkdir(parents=True)
        original=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
        with tarfile.open(original) as tar:
            manifest=json.load(tar.extractfile('manifest.json'));entry,=[e for e in manifest['files'] if e['sha256']==matrix['canonical']['sha256']]
            canonical.write_bytes(tar.extractfile(entry['path']).read())
        with tarfile.open(archive) as tar:
            def packet(name):
                path=assets/'packets'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(tar.extractfile(name).read());return unseal(path)
            result=packet('cell/result.json.gz');binding=packet('cell/binding.json')
            assert all(digest(result[k])==digest(v) for k,v in binding.items())
            terminal=json.load(tar.extractfile('status.json'));assert terminal['stage']=='complete' and terminal['returncode']==0
            assert result['factor']=='width' and result['formal_groups']==0 and result['original_slot']==0
            expected_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','f8c4176'],text=True).strip()
            assert result['code_commit']==expected_commit
            assert result['gpu_uuid']=='GPU-58be08bf-a633-ff91-026d-3b66305e451e'
            reference_path=HERE.parent/'20261204-huginn-single-band/b8.json.gz'
            assert sha256_file(reference_path)==result['reference_sha256']
            reference=unseal(reference_path)
            cell,records,slots=validate_reference(reference,assets,ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz',batch=8)
            assert digest(result['profiles'])==digest(factor_profiles(cell,'width'))
            assert digest(result['samples'])==digest(slots[0]) and result['input_sha256']==[digest(records[k][0]) for k in slots[0]]
            assert digest(result['arena'])==digest(result['original_arena'])==digest(cell['arena'])
            assert len(result['cases'])==1 and not result['interrupted_attempts'] and not result['resumed']
            for name,checksum in result['sources'].items():
                assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{result["code_commit"]}:{name}'])).hexdigest()==checksum
            assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{result["code_commit"]}:scripts/run_huginn_suffix_factor.py'])).hexdigest()==result['runner_sha256']
            methods=[k for k in result['profiles'] if k!='ar']
            summary=paired64.summarize(result['cases'],[slots[0]],records,128,methods,share_prompt_kv=True,require_witnesses=True)
            assert digest(summary)==digest(result['summary']) and result['status']=='ok'
            assert all(v['matched_cases']==1 for v in summary['methods'].values())
            row,=result['cases'];rows=[];ar=None
            audit_allocator_placement(dict(canonical_free_slots=True,arms={k:dict(allocator_placement=t['allocator_placement']) for k,t in row['arms'].items()}))
            for name,t in row['arms'].items():
                saved=packet(f'cell/slot-00/{name}.json.gz');validate_arm(saved,slots[0],records,128,0,True)
                assert digest(saved['timing'])==digest(t) and packet(f'cell/slot-00/{name}.attempt-000.json')['status']=='complete'
                if name=='ar':ar=saved['sequences']
                assert saved['sequences']==ar
                forest=t.get('forest');suffix=forest['suffix'] if forest else {}
                if forest:
                    assert sum(v['executed'] for v in forest['work'].values())==forest['selected_cells']==t['loop_rows']
                    assert all(v['executed']==v['committed']+v['discarded']+v['outstanding'] and not v['outstanding'] for v in forest['work'].values())
                    assert sum(v['committed'] for v in forest['work'].values())==32*t['decoded_tokens']
                rows.append(dict(method=name,width=int(name.removeprefix('forest_n')) if name.startswith('forest_n') else None,
                    tokens_per_second=t['output_tokens']/t['batch_seconds'],seconds=t['batch_seconds'],core_forwards=t['recurrent_forwards'],actual_rows=t['loop_rows'],
                    gamma=32*t['decoded_tokens']/t['loop_steps'],rows_per_decoded_token=t['loop_rows']/t['decoded_tokens'],suffix_executed=sum(v['executed'] for v in suffix.values()),exact=True))
            old=reference['cases'][0]['arms']['forest'];control=row['arms']['forest_n16']
            for key in ('loop_rows','loop_steps','recurrent_forwards'):assert old[key]==control[key]
            for key in ('work','suffix'):assert old['forest'][key]==control['forest'][key]
            assert [r['output_sha256'] for r in old['requests']]==[r['output_sha256'] for r in control['requests']]
    index={r['method']:r for r in rows}
    for r in rows:r['speedup_vs_ar']=r['tokens_per_second']/index['ar']['tokens_per_second']
    with (HERE/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    audit=dict(status='verified_observed_frozen_width_factor',formal_groups=0,observed_groups=1,timed_arms=6,all_exact=True,
        source_commit=result['code_commit'],gpu_uuid=result['gpu_uuid'],original_frozen_sha256=result['original_frozen_sha256'],
        n16_work_and_suffix_match_original_B8_slot=True,goal_complete=False,
        n12_over_n16=index['forest_n12']['tokens_per_second']/index['forest_n16']['tokens_per_second'],
        n12_over_measured_copyloop=index['forest_n12']['tokens_per_second']/index['copyloop']['tokens_per_second'],
        limitations=['Observed slot0 only, not blind or full nine-group confirmation.','Two competing methods measured here; seven other baselines absent.','Static N throughout this mechanism; next live-load candidate is a separate experiment.','Single pass, no variance or stable SOTA claim.'])
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    data=sorted([r for r in rows if r['width']],key=lambda r:r['width'])
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,key,title in zip(axes,('tokens_per_second','core_forwards','actual_rows'),('Output tokens / second','Serial core forwards','Actually computed rows')):
        ax.plot([r['width'] for r in data],[r[key] for r in data],'o-',label='Forest Q4')
        for name,color in (('copyloop','#26734d'),('loopfill','#9d5630')):ax.axhline(index[name][key],label=name,color=color,ls='--')
        ax.set_xticks([8,12,16]);ax.set_xlabel('Candidate width N');ax.set_title(title);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Huginn B8 original slot0: width-only controls — observed-input mechanism')
    fig.savefig(HERE/'performance.png',dpi=150);plt.close(fig)
    table=''.join(f'<tr><td>{r["method"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["speedup_vs_ar"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["suffix_executed"]}</td></tr>' for r in rows)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>B8候选宽度单因素</title><style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}.note{background:#fff1db;padding:16px}</style><h1>N12平衡了实际计算行与串行轮数</h1><p class="note">原冻结B8 slot0，六臂各一次、全部逐token匹配共享SGLang AR，无OOM。输入已观察，不是盲测或完整九组确认，只测CopyLoop、LoopFill两个对手。N12在该组领先不能称为整档SOTA。</p><p>源码f8c4176，GPU7；输出128、warmup4排除，同共同arena和空闲槽位顺序。三个Forest只有N及根包含容量不同，Q4/c=.7、单分支R8/R16/R24保持相同。N16控制的实际core、行、work/suffix及输出hash还与先前完整B8中的同一组逐项一致。</p><img src="performance.png" alt="N8、N12、N16的吞吐、串行core及实际计算行"><table><tr><th>方法</th><th>token/s</th><th>相对AR</th><th>core</th><th>实际行</th><th>后缀实际cell</th></tr>'''+table+'''</table><p>N12比N16高15.52%，实际行少12.35%，core多4.60%；N8再减行却需要更多core。本实验静态N贯穿整组。下一候选将随活跃数在N16/N12/N3间切换，并另做完整B8九组全九对手确认，不把单因素组混入正式成绩。</p><p>本地干净快照与A800各21项检查通过。精简71279byte证据已服务器直传并GET回读，所有输出序列、原输入引用、源码hash与工作守恒重核通过。单次测量不提供方差。GPU6独立高batch队列并行，GPU7仅运行此有限实际工作。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="terminal-evidence.tar.gz">精简完整证据</a> · <a href="terminal-backup.json">线上回读</a> · <a href="../index.html">全部实验</a></p></html>''')
    print(json.dumps(audit))


if __name__=='__main__':main()
