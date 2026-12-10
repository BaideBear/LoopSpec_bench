"""Audit host-work optimization probes; compare execution, not cross-run speed ratios."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT=Path(__file__).resolve().parent
previous=ROOT.parent/'20261203-suffix-gates'
manifest=read_json(ROOT/'launch-manifest.json')
terminal=read_json(ROOT/'terminal.json')
assert {(r['model'],r['batch'],r['baseline_draft']) for r in terminal}=={('ouro-1.4b',64,1),('huginn-3.5b',64,8)}
assert not any(r['failure'] or r['exit_code'] for r in terminal)
metrics=[];equivalence=[]
for model in ('ouro-1.4b','huginn-3.5b'):
    path=ROOT/f'{model}.json.gz';current=read_json(path);old=read_json(previous/path.name)
    assert current['code_commit']==manifest['code_commit']
    assert (current['batch'],current['tokens'])==(64,128)
    for key in ('input_ids','gpu_uuid','model_manifest_sha256','inputs_sha256','baseline_draft_depth'):
        assert current[key]==old[key],key
    metrics.extend(dict(model=model,**r) for r in audit(path))
    for label,result in current['arms'].items():
        source=label.removesuffix('fast')
        if source not in old['arms']:continue
        now,before=result['timing'],old['arms'][source]['timing']
        for key in ('loop_rows','loop_steps','recurrent_forwards'):
            assert now[key]==before[key],(model,label,key)
        if 'forest' in now:
            for key in ('work','generation','suffix'):
                assert now['forest'][key]==before['forest'][key],(model,label,key)
            assert now['forest']['pruning']['trace']==before['forest']['pruning']['trace']
        equivalence.append(dict(model=model,arm=label,previous_arm=source,executed_work_equal=True))
with (ROOT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(metrics[0]),lineterminator='\n');w.writeheader();w.writerows(metrics)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',arms=len(metrics),all_outputs_match_shared_ar=True,
    scope='Once-per-arm development inputs, no mixed64 or causal cross-run speed claim',
    code_commit=manifest['code_commit'],execution_comparisons=equivalence,
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.suffix in ('.gz','.log') or p.name in ('terminal.json','launch-manifest.json')},
    previous_receipts={p.name:sha256_file(p) for p in previous.glob('*.gz')},
),indent=2)+'\n')
labels={'loopcache1':'LoopCache M1','loopfill8':'Original LoopFill N8','suffix4early07fast':'Global N4, threshold 0.7',
 'suffix4early07localfast':'Per-request N4, threshold 0.7','wavefront':'WaveFront d8',
 'generate4singlelate_nosuffixfast':'Global N4, no suffix','suffix4late09fast':'Global N4, threshold 0.9',
 'suffix4late07localfast':'Per-request N4, threshold 0.7'}
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for ax,model in zip(axes,('ouro-1.4b','huginn-3.5b')):
    rows=[r for r in metrics if r['model']==model and r['arm']!='ar']
    bars=ax.barh([labels[r['arm']] for r in rows],[r['speedup'] for r in rows],color=['#7b8b9e' if r['arm'] in ('loopcache1','loopfill8','wavefront') else '#247b77' for r in rows])
    ax.bar_label(bars,fmt='%.3fx',padding=4);ax.invert_yaxis();ax.set_xlim(0,max(r['speedup'] for r in rows)*1.2)
    ax.axvline(1,color='#c37524',ls='--');ax.set(title=f'{model}, B=64',xlabel='Throughput / same-card AR');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Host-work reduction | A800 | 128 tokens/request\nOnce per arm; development prompts only; no mixed64 verdict',fontsize=12)
fig.savefig(ROOT/'speedup.png',dpi=140);fig.savefig(ROOT/'speedup.svg');plt.close(fig)
