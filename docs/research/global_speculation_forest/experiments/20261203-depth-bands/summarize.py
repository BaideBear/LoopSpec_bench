"""Audit and plot the old-cluster Ouro batch extension; no mixed64 verdict."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench.common import read_json
from bench.recurrent.matrix import sha256_file
from scripts.audit_forest_probe import audit

ROOT = Path(__file__).resolve().parent
manifest = read_json(ROOT / 'launch-manifest.json')
terminal = read_json(ROOT / 'terminal.json')
expected = {(model, batch) for _, model, batches in manifest['lanes'] for batch in batches}
assert {(r['model'],r['batch']) for r in terminal} == expected
assert len(terminal) == len(expected) == 9 and not any(r['exit_code'] for r in terminal)
arms = ['ar','loopcache1','loopfill16','feedback4r12raw','feedback4r123zero','feedback4r12305local']
rows = []
for model, batch in sorted(expected):
    path = ROOT / f'{model}-b{batch}.json.gz'
    receipt = read_json(path)
    assert (receipt['model'],receipt['batch'],receipt['tokens'],receipt['code_commit'],receipt['order']) == (
        model,batch,128,manifest['source'],arms)
    rows.extend(dict(model=model,**r) for r in audit(path))
for model in {r['model'] for r in rows}:
    assert len({r['gpu_uuid'] for r in rows if r['model']==model}) == 1
with (ROOT/'metrics.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
(ROOT/'audit.json').write_text(json.dumps(dict(status='verified',arms=len(rows),all_outputs_match_shared_ar=True,
    scope='Once per arm, development only; no frozen mixed64 verdict',code_commit=manifest['source'],
    sources={p.name:sha256_file(p) for p in ROOT.iterdir() if p.suffix in ('.gz','.log') or p.name in ('terminal.json','launch-manifest.json')}
),indent=2)+'\n')
labels={'loopcache1':'LoopCache M1','loopfill16':'LoopFill N16',
        'feedback4r12raw':'Global N4, R1/2, no floor',
        'feedback4r123zero':'Global N4, R1/2/3, floor 1e-12',
        'feedback4r12305local':'Per-request N4, R1/2/3, floor .05'}
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
for col,model in enumerate(('ouro-1.4b','ouro-2.6b')):
    for arm,label in labels.items():
        values=sorted((r for r in rows if r['model']==model and r['arm']==arm),key=lambda r:r['batch'])
        for row,metric in enumerate(('speedup','rows_per_decode_token')):
            axes[row,col].plot([r['batch'] for r in values],[r[metric] for r in values],marker='o',label=label)
    for row in (0,1):
        ax=axes[row,col];ax.set_xscale('log',base=2)
        ticks=sorted({r['batch'] for r in rows if r['model']==model})
        ax.set_xticks(ticks,[str(x) for x in ticks]);ax.grid(alpha=.2);ax.set_xlabel('Batch size (observed points only)')
    axes[0,col].set_title(model);axes[0,col].set_ylabel('Throughput / same-card AR')
    axes[0,col].axhline(1,color='gray',ls='--',lw=.7)
    axes[1,col].set_ylabel('Executed loop rows / decoded token');axes[1,col].axhline(4,color='gray',ls='--',lw=.7)
handles,legend=axes[0,0].get_legend_handles_labels()
fig.legend(handles,legend,loc='outside lower center',ncol=2,fontsize=9)
fig.suptitle('Ouro deeper-feedback development probes | 128 tokens/request | once per arm\nNo B2/B4 observations; not mixed64; one physical GPU per model',fontsize=12)
fig.savefig(ROOT/'batch-speedup.png',dpi=140);fig.savefig(ROOT/'batch-speedup.svg');plt.close(fig)
svg=ROOT/'batch-speedup.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
