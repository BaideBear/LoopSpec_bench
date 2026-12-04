"""Audit the one observed frozen slot; never promote it to a 64-group score."""
import csv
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
from bench.recurrent.forest_evaluation import unseal, validate_arm
from bench.recurrent.matrix import CONFIG, sha256_file
from scripts.audit_forest_probe import audit_allocator_placement
from scripts.run_huginn_suffix_factor import factor_profiles, validate_reference

HERE=Path(__file__).resolve().parent


def main():
    proof=read_json(HERE/'terminal-backup.json')
    archive=HERE/'terminal-evidence.tar.gz'
    assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']==sha256_file(archive)
    assert proof['bytes']==archive.stat().st_size
    matrix=read_json(CONFIG)
    with tempfile.TemporaryDirectory() as temporary:
        assets=Path(temporary)
        canonical=assets/matrix['canonical']['path'];canonical.parent.mkdir(parents=True)
        original=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
        with tarfile.open(original) as tar:
            manifest=json.load(tar.extractfile('manifest.json'))
            item,=[f for f in manifest['files'] if f['sha256']==matrix['canonical']['sha256']]
            canonical.write_bytes(tar.extractfile(item['path']).read())
        with tarfile.open(archive) as tar:
            def packet(name):
                path=assets/'packets'/name;path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(tar.extractfile(name).read());return unseal(path)
            result=packet('cell/result.json.gz');binding=packet('cell/binding.json')
            assert all(digest(result[k])==digest(v) for k,v in binding.items())
            status=json.load(tar.extractfile('status.json'))
            assert status['stage']=='complete' and status['returncode']==0 and status['cell_status']=='ok'
            reference_path=HERE.parent/'20261204-huginn-frozen64-d8-historical/b4.json.gz'
            assert sha256_file(reference_path)==result['reference_sha256']
            reference=unseal(reference_path)
            _,records,slots=validate_reference(reference,assets,ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz')
            assert digest(result['profiles'])==digest(factor_profiles(reference['cell']))
            assert result['role']=='observed_frozen_slot_mechanism_not_full64' and result['formal_groups']==0
            assert result['original_slot']==0 and digest(result['samples'])==digest(slots[0])
            assert result['input_sha256']==[digest(records[k][0]) for k in slots[0]]
            assert not result['interrupted_attempts'] and not result['resumed'] and len(result['cases'])==1
            for name,checksum in result['sources'].items():
                assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{result["code_commit"]}:{name}'])).hexdigest()==checksum
            assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{result["code_commit"]}:scripts/run_huginn_suffix_factor.py'])).hexdigest()==result['runner_sha256']
            methods=[k for k in result['profiles'] if k!='ar']
            summary=paired64.summarize(result['cases'],[slots[0]],records,128,methods,share_prompt_kv=True,require_witnesses=True)
            assert digest(summary)==digest(result['summary']) and result['status']=='ok'
            assert all(v['matched_cases']==1 for v in summary['methods'].values())
            row,=result['cases'];ar_sequences=None;rows=[]
            audit_allocator_placement(dict(canonical_free_slots=True,arms={k:dict(allocator_placement=v['allocator_placement']) for k,v in row['arms'].items()}))
            for name,timing in row['arms'].items():
                saved=packet(f'cell/slot-00/{name}.json.gz')
                assert digest(saved['timing'])==digest(timing)
                validate_arm(saved,slots[0],records,128,0,True)
                assert packet(f'cell/slot-00/{name}.attempt-000.json')['status']=='complete'
                if name=='ar':ar_sequences=saved['sequences']
                assert saved['sequences']==ar_sequences
                suffix=timing.get('forest',{}).get('suffix',{})
                sums={k:sum(v[k] for v in suffix.values()) for k in ('created','executed','committed','discarded','outstanding')}
                assert sums['executed']==sums['committed']+sums['discarded']+sums['outstanding']
                rows.append(dict(method=name,tokens_per_second=timing['output_tokens']/timing['batch_seconds'],
                    seconds=timing['batch_seconds'],core_forwards=timing['recurrent_forwards'],actual_rows=timing['loop_rows'],
                    gamma=32*timing['decoded_tokens']/timing['loop_steps'],rows_per_decoded_token=timing['loop_rows']/timing['decoded_tokens'],
                    **{'suffix_'+k:v for k,v in sums.items()},exact=True))
            indexed={r['method']:r for r in rows}
            assert indexed['forest_q0']['suffix_executed']==0 and indexed['forest_q4']['suffix_executed']>0
    with (HERE/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    audit=dict(role=result['role'],formal_groups=0,observed_groups=1,timed_arms=6,all_exact=True,
        source_commit=result['code_commit'],gpu_uuid=result['gpu_uuid'],original_frozen_sha256=result['original_frozen_sha256'],
        input_sha256=result['input_sha256'],terminal_archive_sha256=proof['sha256'],backup_readback_verified=True,goal_complete=False,
        q4_over_q0=indexed['forest_q4']['tokens_per_second']/indexed['forest_q0']['tokens_per_second'],
        q4_over_measured_loopfill=indexed['forest_q4']['tokens_per_second']/indexed['loopfill']['tokens_per_second'],
        suffix_counts={k:{n:v for n,v in r.items() if n.startswith('suffix_')} for k,r in indexed.items()},
        limitations=['Observed original B4 slot0, not blind or full nine-group confirmation.',
          'Only CopyLoop and LoopFill controls; remaining seven baselines absent here.',
          'Single pass per arm, no variance or stable SOTA guarantee.',
          'Suffix counters count actual computed depth cells, not emitted output tokens.'])
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,key,title in zip(axes,('tokens_per_second','core_forwards','actual_rows'),('Output tokens / second','Serial core forwards','Actually computed rows')):
        ax.barh([r['method'] for r in rows],[r[key] for r in rows],color=['#cc6b32' if r['method']=='forest_q4' else '#397daf' for r in rows])
        ax.set_title(title);ax.grid(axis='x',alpha=.2)
    fig.suptitle('Huginn B4 original slot0: suffix Q0 vs Q4 — observed-input mechanism only')
    fig.savefig(HERE/'performance.png',dpi=150);plt.close(fig)
    table=''.join(f'<tr><td>{r["method"]}</td><td>{r["tokens_per_second"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_rows"]}</td><td>{r["suffix_executed"]}</td><td>{r["suffix_committed"]}</td></tr>' for r in rows)
    (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Huginn B4 后缀单因素实验</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}th,td{padding:10px;border-bottom:1px solid #ddd}.note{background:#fff1db;padding:16px}</style><h1>低负载后缀展开：增加计算行，减少串行轮数</h1><p class="note">这是已观察的原冻结B4第一组机制实验，不是完整64组或整档SOTA。只包含CopyLoop、LoopFill两个对手；新统一候选需另外进行九组、全九对手确认。每臂一次，同GPU7、同arena、同输入，共享全深度SGLang AR，warmup4不计时。六臂全部逐token一致，无OOM、中断或重测。</p><p>两个控制Forest都为N16、单分支R8/R16/R24、c=.7，仅Q0/Q4检索预算不同。Q4的87.304 token/s相对Q0的52.271高67.0%，比同轮LoopFill的74.996高16.4%。core1176→696，实际行18848→32128；后缀实际执行19072个深度计算单元，9600被提交、9472被丢弃。计数不是输出token数量。当前Forest的低并发检索门槛没有在B4触发；因此继续使用旧配置不能获得此收益。</p><img src="performance.png" alt="吞吐、串行轮数、实际计算行"><table><tr><th>方法</th><th>token/s</th><th>core</th><th>实际行</th><th>后缀执行cell</th><th>后缀提交cell</th></tr>'''+table+'''</table><p>新统一候选预声明为活跃数≤8使用N16/Q4，其他情况N3/Q0；随真实活跃数切换，不看答案或样本ID。此处Q4是恒定原语，用于隔离后缀机制，不把它与随后新候选的九组速度合并。没有新PackLoop校准或HF AR。六臂完整输出序列、配置、源码hash、物理槽位、启动命令与日志在精简证据包内。</p><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计</a> · <a href="terminal-evidence.tar.gz">完整精简证据</a> · <a href="terminal-backup.json">共享存储回读</a> · <a href="../index.html">全部实验</a></p></html>''')
    print(json.dumps(audit))


if __name__=='__main__':main()
