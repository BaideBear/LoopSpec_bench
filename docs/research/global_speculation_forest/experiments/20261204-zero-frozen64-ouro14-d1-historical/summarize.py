"""Reopen the zero-pause candidate's original frozen cells and verify complete controls."""
import csv,json,subprocess,tarfile,tempfile
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import ROOT,digest,read_json
from bench.recurrent import paired64
from bench.recurrent.forest_evaluation import unseal
from bench.recurrent.forest import ForestConfig
from bench.recurrent.matrix import CONFIG,sha256_file
from scripts.plan_forest_mixed64 import BASELINES,ORIGINAL_FROZEN_SHA,arm_specs
from scripts.audit_forest_probe import audit_allocator_placement,audit_zero_pause
HERE=Path(__file__).resolve().parent
FROZEN=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz'
ARCHIVE=ROOT/'docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz'
METHODS=[*BASELINES,'forest']

def main():
 assert sha256_file(FROZEN)==ORIGINAL_FROZEN_SHA
 matrix=read_json(CONFIG);rows=[];coverage=[];per_group=[];gates=Counter();placement_signatures=set()
 backup=read_json(HERE/'terminal-backup.json')
 assert backup['readback_verified'] and backup['sha256']==backup['readback_sha256']
 terminal=read_json(HERE/'status.json')
 assert terminal['stage']=='complete' and all(x['returncode']==0 and x['complete'] for x in terminal['terminal'])
 with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
  assets=Path(tmp);canonical=assets/matrix['canonical']['path'];canonical.parent.mkdir(parents=True)
  with tarfile.open(ARCHIVE) as tar:
   manifest=json.load(tar.extractfile('manifest.json'))
   item,=[m for m in manifest['files'] if m['sha256']==matrix['canonical']['sha256']]
   canonical.write_bytes(tar.extractfile(item['path']).read())
  for batch in matrix['batch_sizes']:
   path=HERE/f'b{batch}.json.gz'
   if not path.exists():
    coverage.append(dict(batch=batch,status='not_measured',groups=0));continue
   p=unseal(path);binding=unseal(HERE/f'b{batch}-binding.json')
   assert all(digest(p[k])==digest(v) for k,v in binding.items())
   assert p['canonical_free_slots'] and p['original_frozen_sha256']==ORIGINAL_FROZEN_SHA
   cell=p['cell'];assert (cell['model'],cell['draft'],cell['workload'],cell['batch'])==('ouro-1.4b',1,'historical',batch)
   # New opt-in fields default to disabled. Normalize only those defaults;
   # pinned producer source hashes below still verify the original behavior.
   actual=deepcopy(cell['arms'])
   actual['forest']['config']=asdict(ForestConfig(**actual['forest']['config']))
   assert digest(actual)==digest(arm_specs('ouro-1.4b',1,'load_joint16_pausezero_ouro'))
   for name,checksum in p['sources'].items():
    assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{p["code_commit"]}:{name}'])).hexdigest()==checksum
   assert sha256(subprocess.check_output(['git','-C',str(ROOT),'show',f'{p["code_commit"]}:scripts/run_forest_mixed64.py'])).hexdigest()==p['runner_sha256']
   records,cases=paired64.load_cases(matrix,assets,None,'ouro-1.4b','historical',batch)
   slots=paired64.frozen_slots((FROZEN,ORIGINAL_FROZEN_SHA),matrix,'ouro-1.4b','historical',batch,records,cases)
   summary=paired64.summarize(p['cases'],slots,records,128,METHODS,share_prompt_kv=False,require_witnesses=True)
   assert digest(summary)==digest(p['summary'])
   exact=all(v['matched_cases']==len(slots) for v in summary['methods'].values())
   assert p['status']==('ok' if exact else 'mismatch')
   for case in p['cases']:
    audit_allocator_placement(dict(canonical_free_slots=True,arms={k:dict(allocator_placement=v['allocator_placement']) for k,v in case['arms'].items()}))
    for a in case['arms'].values():
     state=a['allocator_placement'];placement_signatures.add((state['slots'],state['after_sha256']))
    f=case['arms']['forest']['forest'];assert f['config']['skip_feedback_confidence'] is None and f['config']['pause_zero_min_active']==32
    audit_zero_pause(f,4)
    for key,value in f['zero_pause'].items():
     if key!='minimum_active':gates['pause/'+key]+=value
    for by_depth in f['readout_gates'].values():
     for depth,c in by_depth.items():
      assert c['eligible']==c['executed']+c['skipped']
      assert int(depth) in f['draft_depths'] and (int(depth)!=min(f['draft_depths']) or c['skipped']==0)
      for key,value in c.items():gates[f'R{depth}/{key}']+=value
    rates={m:a['output_tokens']/a['batch_seconds'] for m,a in case['arms'].items()}
    per_group.append(dict(batch=batch,slot=case['slot'],samples=case['samples'],rates=rates))
   best=max(BASELINES,key=lambda k:summary['methods'][k]['timing']['tokens_per_second'])
   best_rate=summary['methods'][best]['timing']['tokens_per_second'];ar=summary['shared_ar']['tokens_per_second']
   coverage.append(dict(batch=batch,status=p['status'],groups=len(slots),strongest_baseline=best,source_sha256=sha256_file(path)))
   for name in ('ar',*METHODS):
    arms=[r['arms'][name] for r in p['cases']];tokens=sum(a['output_tokens'] for a in arms);seconds=sum(a['batch_seconds'] for a in arms)
    matched=name=='ar' or summary['methods'][name]['matched_cases']==len(slots)
    rows.append(dict(batch=batch,method=name,groups=len(slots),output_tokens=tokens,seconds=seconds,tokens_per_second=tokens/seconds,
      speedup_vs_ar=tokens/seconds/ar if matched else None,relative_to_strongest_baseline=tokens/seconds/best_rate if matched else None,
      strongest_baseline=best,core_forwards=sum(a['recurrent_forwards'] for a in arms),actual_loop_rows=sum(a['loop_rows'] for a in arms),exact=matched))
 assert rows
 with (HERE/'metrics.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
 audit=dict(status='verified_terminal_cells',coverage=coverage,original_frozen_sha256=ORIGINAL_FROZEN_SHA,completed_groups=sum(x['groups'] for x in coverage),
   planned_panel_groups=64,candidate='load_joint16_pausezero_ouro',full_panel_complete=sum(x['groups'] for x in coverage)==64,
   candidate_tiers_clearing_controls=sum(r['method']=='forest' and r['exact'] and r['relative_to_strongest_baseline']>=1 for r in rows),
   allocator_signatures=[dict(slots=n,sha256=s) for n,s in sorted(placement_signatures)],pause_counters=dict(gates),goal_complete=False,
   scope='Observed historical frozen inputs: exploratory candidate confirmation; other tiers remain missing; PackLoop costs transferred')
 (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(HERE/'per-group.json').write_text(json.dumps(per_group,indent=2)+'\n')
 assert all(r['exact'] for r in rows),'Mismatch retained; do not draw qualified speedup plots'
 fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 data=sorted(rows,key=lambda r:r['tokens_per_second'])
 for ax,field,title in zip(axes,('tokens_per_second','speedup_vs_ar'),('Output tokens / second','Speedup vs shared SGLang AR')):
  ax.barh([r['method'] for r in data],[r[field] for r in data],color=['#d27b32' if r['method']=='forest' else '#397cb0' for r in data]);ax.set_title(title);ax.grid(axis='x',alpha=.2)
 fig.suptitle(f'Frozen Ouro-1.4B d1 historical B64 — {audit["completed_groups"]} original groups, zero-only bounded pause')
 fig.savefig(HERE/'performance.png',dpi=150);plt.close(fig)
 table=''.join(f'<tr><td>{r["batch"]}</td><td>{r["method"]}</td><td>{r["tokens_per_second"]:.2f}</td><td>{r["speedup_vs_ar"]:.3f}</td><td>{r["relative_to_strongest_baseline"]:.3f}</td><td>{r["core_forwards"]}</td><td>{r["actual_loop_rows"]}</td></tr>' for r in rows)
 (HERE/'report.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>冻结B64零分暂停确认</title><style>body{font:16px system-ui;max-width:1350px;margin:32px auto;padding:20px;line-height:1.6}img{max-width:100%}td,th{padding:9px;border-bottom:1px solid #ddd}.note{background:#fff3df;padding:16px}</style><h1>原冻结B64九组：零分暂停与全部九个baseline</h1><p>源码e06d507，Ouro-1.4B/d1/historical，原64次执行计划中的B64九组，顺序和输入不变。每臂每组一次，共享同卡全深度SGLang AR，全部方法统一计时前空闲逻辑槽位顺序。原始输出、工作与冻结输入重新审计。</p><p class="note">同一historical面板已经被观察，本轮属于探索确认，不是新的盲测。其他batch及模型尚未由此候选覆盖。PackLoop沿用旧成本字节并披露GPU UUID差异，不重新校准。未与旧noncanonical结果拼接绝对曲线。</p><img src="performance.png" alt="冻结B64完整方法吞吐与加速"><table><tr><th>B</th><th>方法</th><th>token/s</th><th>相对AR</th><th>相对最强</th><th>core</th><th>实际行</th></tr>'''+table+'''</table><p><a href="metrics.csv">CSV</a> · <a href="audit.json">审计与缺项</a> · <a href="per-group.json">逐组结果</a> · <a href="terminal-backup.json">共享存储回读</a> · <a href="README.md">结论</a> · <a href="../index.html">全部实验</a></p></html>''')
 print(json.dumps(audit))

if __name__=='__main__':main()
