"""Audit an immutable prefix snapshot; never promote it to a complete frozen cell."""
import csv,json,subprocess,tarfile,tempfile
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import ROOT,digest,read_json
from bench.recurrent import paired64
from bench.recurrent.forest import ForestConfig
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.matrix import CONFIG,sha256_file
from scripts.audit_forest_probe import audit_allocator_placement
from scripts.plan_forest_mixed64 import BASELINES,ORIGINAL_FROZEN_SHA,arm_specs
HERE=Path(__file__).resolve().parent
FROZEN=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
ARCHIVE=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
METHODS=[*BASELINES,'forest']
assert sha256_file(FROZEN)==ORIGINAL_FROZEN_SHA
header=unseal(HERE/'binding.json');cell=header['cell'];assert (cell['model'],cell['draft'],cell['workload'],cell['batch'])==('huginn-3.5b',8,'historical',64)
actual=deepcopy(cell['arms']);actual['forest']['config']=asdict(ForestConfig(**actual['forest']['config']))
assert digest(actual)==digest(arm_specs('huginn-3.5b',8,'load_joint16_quiet_metadata'))
for path,checksum in header['sources'].items():assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{header["code_commit"]}:{path}'])).hexdigest()==checksum
assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{header["code_commit"]}:scripts/run_forest_mixed64.py'])).hexdigest()==header['runner_sha256']
proof=read_json(HERE/'progress-backup.json');assert proof['readback_verified'] and proof['sha256']==proof['readback_sha256']
paths=sorted((HERE/'completed').glob('slot-*/complete.json.gz'));count=len(paths)
assert count==proof['completed_groups']==4 and count<cell['timed_cases']==9
assert [x.parent.name for x in paths]==[f'slot-{i:02d}' for i in range(count)]
rows=[unseal(p) for p in paths];assert all(r['binding_sha256']==digest(header) for r in rows)
rows=[r['row'] for r in rows]
matrix=read_json(CONFIG)
with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
 assets=Path(tmp);canonical=assets/matrix['canonical']['path'];canonical.parent.mkdir(parents=True)
 with tarfile.open(ARCHIVE) as tar:
  manifest=json.load(tar.extractfile('manifest.json'));item,=[x for x in manifest['files'] if x['sha256']==matrix['canonical']['sha256']]
  canonical.write_bytes(tar.extractfile(item['path']).read())
 records,cases=paired64.load_cases(matrix,assets,None,'huginn-3.5b','historical',64)
 all_slots=paired64.frozen_slots((FROZEN,ORIGINAL_FROZEN_SHA),matrix,'huginn-3.5b','historical',64,records,cases)
 assert digest(all_slots)==digest(cell['samples'])
 summary=paired64.summarize(rows,all_slots[:count],records,128,METHODS,share_prompt_kv=True,require_witnesses=True)
for row in rows:
 audit_allocator_placement(dict(canonical_free_slots=True,arms={k:dict(allocator_placement=v['allocator_placement']) for k,v in row['arms'].items()}))
 for name,spec in cell['arms'].items():
  t=row['arms'][name]
  if spec['quiet_window']>1:assert t['quiet_scheduling']['window']==spec['quiet_window']
  if spec['atomic_cycles']:assert t['atomic_cycles']['scheduler_steps']<t['recurrent_forwards']
assert all(m['matched_cases']==count for m in summary['methods'].values())
rates={name:sum(r['arms'][name]['output_tokens'] for r in rows)/sum(r['arms'][name]['batch_seconds'] for r in rows) for name in ('ar',*METHODS)}
best=max(BASELINES,key=rates.get);ar=rates['ar'];metrics=[]
for name,rate in rates.items():
 metrics.append(dict(batch=64,method=name,completed_groups=count,planned_groups=9,tokens_per_second=rate,speedup_vs_ar=rate/ar,relative_to_best_completed_control=rate/rates[best],strongest_completed_control=best,core=sum(r['arms'][name]['recurrent_forwards'] for r in rows),rows=sum(r['arms'][name]['loop_rows'] for r in rows)))
with (HERE/'metrics.csv').open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=list(metrics[0]),lineterminator='\n');w.writeheader();w.writerows(metrics)
per_group=[dict(slot=r['slot'],samples=r['samples'],rates={k:v['output_tokens']/v['batch_seconds'] for k,v in r['arms'].items()}) for r in rows]
(HERE/'per-group.json').write_text(json.dumps(per_group,indent=2)+'\n')
(HERE/'audit.json').write_text(json.dumps(dict(status='verified_immutable_prefix_not_complete_cell',completed_groups=count,planned_groups=9,all_completed_outputs_match_shared_ar=True,
 original_frozen_sha256=ORIGINAL_FROZEN_SHA,source_commit=header['code_commit'],rates=rates,strongest_completed_control=best,
 candidate_relative_to_completed_controls=rates['forest']/rates[best],formal_terminal_cell=False,goal_complete=False,
 full_sota_coverage=False,scope='Only the original first four frozen groups; original prefix preserved, no selective groups. Other drafts and remaining five groups not covered.',sources={str(p.relative_to(HERE)):sha256_file(p) for p in paths}),indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
ordered=sorted(metrics,key=lambda r:r['tokens_per_second'])
axes[0].barh([r['method'] for r in ordered],[r['tokens_per_second'] for r in ordered],color=['#d07732' if r['method']=='forest' else '#3c78ab' for r in ordered]);axes[0].set_title('Aggregate throughput — first 4 / 9 groups');axes[0].grid(axis='x',alpha=.2)
for name in ('forest','wavefront','loopspec_dual','packloop'):
 axes[1].plot([r['slot']+1 for r in per_group],[r['rates'][name] for r in per_group],'o-',label=name)
axes[1].set_xticks(range(1,count+1));axes[1].set_xlabel('Original frozen group');axes[1].set_title('Same B64: input-group variation');axes[1].grid(alpha=.2);axes[1].legend()
fig.suptitle('Huginn-3.5B d8 B64 — immutable partial snapshot, not final SOTA')
fig.savefig(HERE/'progress.png',dpi=150);plt.close(fig)
table=''.join(f'<tr><td>{r["method"]}</td><td>{r["tokens_per_second"]:.2f}</td><td>{r["speedup_vs_ar"]:.3f}</td><td>{r["core"]}</td></tr>' for r in metrics)
(HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Huginn冻结B64前四组快照</title><style>body{font:16px system-ui;max-width:1350px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.note{background:#fff3df;padding:16px}</style><h1>Huginn d8/B64：原冻结前4/9组的不可变快照</h1><p>全部已完成方法逐token匹配同组共享SGLang AR，无OOM。源码05a08f1，GPU6，同一物理arena；固定R8/R16/R24全局N3候选。按原顺序取完整前缀，未跳组或挑结果。</p><p class="note">这不是完整cell或SOTA结论。后五组仍未由此快照覆盖；其他草稿未比较。PackLoop仍有跨卡成本复用与493个shape估计点。图右是同B的输入组变化，不是batch曲线。完整结果将另行保存，本快照保持原样。</p><img src="progress.png" alt="前四组汇总吞吐和逐组变化"><table><tr><th>方法</th><th>token/s</th><th>相对AR</th><th>core</th></tr>'''+table+'''</table><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与覆盖范围</a> · <a href="progress-backup.json">集群直传回读</a> · <a href="../index.html">全部实验</a></p></html>''')
print(json.dumps(dict(completed=count,best=best,forest=rates['forest'],control=rates[best],ratio=rates['forest']/rates[best])))
