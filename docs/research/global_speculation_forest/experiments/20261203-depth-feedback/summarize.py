"""Audit and render deeper-checkpoint controls on the fixed development batch."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit
ROOT=Path(__file__).resolve().parent
manifest=read_json(ROOT/'launch-manifest.json')
terminal=read_json(ROOT/'terminal.json')
assert len(terminal)==2 and {(r['model'],r['batch'],r['baseline_draft']) for r in terminal}=={('ouro-1.4b',64,1),('huginn-3.5b',64,8)}
assert not any(r['failure'] or r['exit_code'] for r in terminal)
rows=[]
for plan in manifest['plans']:
 p=ROOT/f"{plan['model']}.json.gz";packet=read_json(p)
 assert (packet['code_commit'],packet['model'],packet['batch'],packet['tokens'],packet['order'])==(manifest['code_commit'],plan['model'],64,128,plan['arms'])
 rows.extend(dict(model=plan['model'],**r) for r in audit(p))
with (ROOT/'metrics.csv').open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',arms=len(rows),all_outputs_match_shared_ar=True,
 code_commit=manifest['code_commit'],scope='Once per arm; development only; no mixed64 SOTA claim',
 sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.suffix in ('.gz','.log') or p.name in ('terminal.json','launch-manifest.json')},
),indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
for ax,model in zip(axes,('ouro-1.4b','huginn-3.5b')):
 selected=[r for r in rows if r['model']==model and r['arm']!='ar']
 def label(arm):
  if arm=='loopcache1':return 'LoopCache M1'
  if arm=='wavefront':return 'WaveFront d8'
  d='R1/R2/R3' if 'r123' in arm else 'R1/R2' if 'r12' in arm else 'R8/R16' if 'r816' in arm else 'R8'
  gate='no floor' if arm.endswith('raw') else 'floor 1e-12' if arm.endswith('zero') else 'floor 0.05'
  return f"{d}, {gate}"+('\nper-request N4' if arm.endswith('local') else '\nglobal N4')
 bars=ax.barh([label(r['arm']) for r in selected],[r['speedup'] for r in selected],color=['#7b8b9e' if r['arm'] in ('loopcache1','wavefront') else '#247b77' for r in selected])
 ax.bar_label(bars,fmt='%.3fx',padding=4);ax.invert_yaxis();ax.set_xlim(0,max(r['speedup'] for r in selected)*1.18)
 ax.axvline(1,color='#c37524',ls='--');ax.set(title=f'{model}, B=64',xlabel='Throughput / same-card AR');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Deeper readout and confidence feedback | A800 | 128 tokens/request\nOnce per arm; development prompts only; no mixed64 verdict',fontsize=12)
fig.savefig(ROOT/'speedup.png',dpi=140);fig.savefig(ROOT/'speedup.svg');plt.close(fig)
